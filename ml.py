"""
ml.py — 機械学習で打席結果の確率を予測する（2026-12-03）

  1. クラスタリング（教師なし）: 打者・投手を成績の特徴で k-means に分ける
       打者: 三振・四死球・本塁打・二三塁打・単打の割合
       投手: 奪三振・与四死球・被本塁打の割合、速球の平均球速、速球と曲がる球の割合（players.csv の球種データ）
       クラスター数はシルエット係数で 3〜6 から選ぶ。100打席（対戦打者）以上の選手で学習
  2. 打席結果の予測（教師あり）: 1打席の結果 7 種類（三振・凡退・四死球・単打・二塁打・三塁打・本塁打）の確率を、
       勾配ブースティング（scikit-learn の HistGradientBoostingClassifier）で予測する
       特徴量: 打者の割合（7）・投手の割合（7）・log5 で合成した確率（7）・打席数、アウト・走者、ホーム/ビジター、
               打者と投手の左右、打者・投手のクラスター
  3. 期待得点: 打席の得点価値の予測 = Σ 確率(結果) × 平均 ΔRE(状況, 結果)
       期待得点（機械学習。アプリのメインの予測）= RE24[アウト, 走者] + 打席の得点価値の予測
       平均 ΔRE(状況, 結果) は学習データで、その状況でその結果が出たときの ΔRE の平均

リーク対策: 学習に使う打席の「打者・投手の割合」は、その打席を含まない試合だけから計算する
（試合を 5 つに分け、残りの 4 つから計算する。out-of-fold）。クラスターもその割合から決める。
自分の結果が特徴量に入っていると、選手の割合を過信したモデルになるため。

検証（validate.py --ml、2026年）: 勾配ブースティングは log5（今のシミュレーション）より log loss が小さく、
打席の得点価値（ΔRE）の誤差も、足し算の式（RE24 + k(w − lg)）より小さい。クラスターの上乗せはほぼない。
"""
import numpy as np
import pandas as pd

from core import (RUNNER_LABEL, RUNNER_MAP, add_result_columns, attach_player_info, normalize_player_id,
                  fastball_velocity, FORM_RATE, FORM_SIGN, past_event_counts, year_weights, PAST_DECAY, SEASON_NOW)

EVENTS = ['SO', 'OUT', 'BB', '1B', '2B', '3B', 'HR']
EVENT_LABEL = {'SO': '三振', 'OUT': '凡退', 'BB': '四死球', '1B': '単打', '2B': '二塁打', '3B': '三塁打', 'HR': '本塁打'}
EVENT_OF_CODE = {'SO': 'SO', 'OUT': 'OUT', 'SF': 'OUT', 'SAC': 'OUT',
                 'BB': 'BB', 'IBB': 'BB', 'HBP': 'BB', '1B': '1B', '2B': '2B', '3B': '3B', 'HR': 'HR'}
ON_BASE = np.array([e in ('BB', '1B', '2B', '3B', 'HR') for e in EVENTS])

C_RATE = 100           # 打者・投手の割合をリーグ平均へ寄せる強さ（打席数）
N_FOLDS = 5            # out-of-fold の分割数
MIN_PA_CLUSTER = 100   # クラスタリングに使う最低打席数・対戦打者数
K_RANGE = range(3, 7)  # クラスター数の候補
FASTBALL_KINDS = ('ストレート', 'ツーシーム', 'シュート')
BREAKING_KINDS = ('スライダー', 'カーブ', 'カットボール', 'スラーブ', 'スイーパー')
BATTER_FEATS = {'三振': 'SO', '四死球': 'BB', '本塁打': 'HR', '二三塁打': 'XBH', '単打': '1B'}
PITCHER_FEATS = ['奪三振', '与四死球', '被本塁打', '球速', '速球の割合', '曲がる球の割合']
# 比べる機械学習モデル（どれも1打席の結果7種類の確率を、同じ特徴量で予測する。2026-12-17）
ML_MODELS = {'gb': '勾配ブースティング', 'logit': '多項ロジスティック回帰', 'rf': 'ランダムフォレスト',
             'mlp': 'ニューラルネットワーク'}
GB_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                 l2_regularization=1.0, early_stopping=True, validation_fraction=0.1, random_state=0)


# ============================================================
# 下ごしらえ
# ============================================================
def prepare_pa(df_runs: pd.DataFrame, df_players: pd.DataFrame | None) -> pd.DataFrame:
    """calc_runs_after の出力から、結果が7種類のどれかに決まる打席だけを取り出し、学習に使う列を付ける"""
    d = attach_player_info(add_result_columns(df_runs), df_players)
    d['ev'] = d['結果'].map(EVENT_OF_CODE)
    d = d[d['ev'].notna() & d['打者ID'].notna() & d['投手ID'].notna()].copy()
    d['y'] = d['ev'].map({e: i for i, e in enumerate(EVENTS)}).astype(int)
    d['gid'] = d['game_id'].astype(int)
    d['ri'] = d['ランナー'].fillna('').map(RUNNER_MAP).fillna(0).astype(int)
    d['home'] = (~d['イニング'].astype(str).str.contains('表')).astype(int)
    return d


def _rates(src: pd.DataFrame, col: str, lg: np.ndarray, pitcher_bat: tuple | None = None,
           past: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """
    選手ごとの結果の割合（リーグ平均へ C_RATE 打席分寄せる）と打席数。
    pitcher_bat = (投手の打者の集合, 投手の打撃の割合) を渡すと、投手が打つ打席は「投手の打撃の平均」へ寄せる
    （セ・リーグは DH なし。リーグ平均へ寄せると投手が平均的な打者に見えてしまう）
    past = 過去シーズンの結果の数（core.past_event_counts、重み付き）を渡すと、今季の打席に足して数える（2026-12-10）
    """
    cnt = pd.crosstab(src[col], src['ev']).reindex(columns=EVENTS, fill_value=0).astype(float)
    if past is not None and len(past):
        idx = cnt.index.union(past.index)
        cnt = cnt.reindex(idx, fill_value=0.0) + past.reindex(idx, fill_value=0.0)[EVENTS]
    n = cnt.sum(axis=1)
    prior = np.tile(lg, (len(cnt), 1))
    if pitcher_bat is not None:
        is_p = cnt.index.isin(list(pitcher_bat[0]))
        prior[is_p] = pitcher_bat[1]
    r = (cnt.to_numpy() + C_RATE * prior) / (n.to_numpy()[:, None] + C_RATE)
    return pd.DataFrame(r, index=cnt.index, columns=EVENTS), n


def _pitcher_batting(d: pd.DataFrame, lg: np.ndarray) -> tuple[set, np.ndarray, set]:
    """
    (打席に立つ投手の集合, 投手の打撃の割合, 投手全員の集合)。打席に立つ投手 = 投手として対戦した打者数が
    自分の打席数以上の選手（二刀流で打者として出ている選手は除く）
    """
    bf = d['投手ID'].value_counts()
    pa = d['打者ID'].value_counts()
    pb = set(pa.index[pd.Series(pa.index, index=pa.index).map(bf).fillna(0).to_numpy() >= pa.to_numpy()])
    rows = d[d['打者ID'].isin(pb)]
    # 結果の数が 0 の種類（序盤の三塁打など）があると確率 0 → log5 の log が -inf になるので、リーグ平均を 10 打席分混ぜる
    cnt = rows['ev'].value_counts().reindex(EVENTS).fillna(0).to_numpy()
    dist = (cnt + 10 * lg) / (cnt.sum() + 10) if len(rows) >= 50 else lg
    return pb, dist, set(bf.index)


def _pitch_mix(s, kinds) -> float:
    """球種データ（「球種:最高:平均:割合;…」）から、kinds の球種の割合の合計（0〜1）"""
    if not isinstance(s, str):
        return np.nan
    total = 0.0
    for item in s.split(';'):
        p = item.split(':')
        if len(p) >= 4 and p[0] in kinds:
            try:
                total += float(p[3])
            except ValueError:
                pass
    return total / 100


def _pitch_profile(df_players: pd.DataFrame | None) -> pd.DataFrame:
    """投手の球速・球種の割合（index=選手ID）"""
    if df_players is None or df_players.empty or '球種データ' not in df_players:
        return pd.DataFrame(columns=['球速', '速球の割合', '曲がる球の割合'])
    pl = df_players.assign(選手ID=df_players['選手ID'].apply(normalize_player_id)).drop_duplicates('選手ID')
    pl = pl.set_index('選手ID')['球種データ']
    return pd.DataFrame({'球速': pl.apply(fastball_velocity),
                         '速球の割合': pl.apply(lambda s: _pitch_mix(s, FASTBALL_KINDS)),
                         '曲がる球の割合': pl.apply(lambda s: _pitch_mix(s, BREAKING_KINDS))}).astype(float)


def _batter_cluster_x(r: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({'三振': r['SO'], '四死球': r['BB'], '本塁打': r['HR'],
                         '二三塁打': r['2B'] + r['3B'], '単打': r['1B']}, index=r.index)


def _pitcher_cluster_x(r: pd.DataFrame, prof: pd.DataFrame, fill: pd.Series) -> pd.DataFrame:
    x = pd.DataFrame({'奪三振': r['SO'], '与四死球': r['BB'], '被本塁打': r['HR']}, index=r.index)
    p = prof.reindex(r.index)
    for c in ('球速', '速球の割合', '曲がる球の割合'):
        x[c] = p[c].fillna(fill[c]) if c in p else fill[c]
    return x.astype(float)


def _fit_cluster(x: pd.DataFrame, n: pd.Series, kind: str) -> dict:
    """k-means（標準化した特徴量）。クラスター数はシルエット係数で選ぶ"""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    nn = n.reindex(x.index).fillna(0)
    big = x[nn >= MIN_PA_CLUSTER]
    if len(big) < 30:   # 学習データが少ない（シーズン序盤など）ときは打席の多い 30 人で学習する
        big = x.loc[nn.nlargest(min(30, len(x))).index]
    sc = StandardScaler().fit(big)
    z = sc.transform(big)
    best = None
    scores = {}
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(z)
        scores[k] = float(silhouette_score(z, km.labels_))
        if best is None or scores[k] > scores[best[0]]:
            best = (k, km)
    k, km = best
    centers = pd.DataFrame(sc.inverse_transform(km.cluster_centers_), columns=x.columns)
    centers['人数'] = pd.Series(km.labels_).value_counts().reindex(range(k)).fillna(0).astype(int).to_numpy()
    zc = pd.DataFrame(km.cluster_centers_, columns=x.columns)
    centers.insert(0, '名前', [_cluster_name(zc.loc[i], kind) for i in range(k)])
    return {'k': k, 'km': km, 'scaler': sc, 'centers': centers, 'silhouette': scores}


_WORDS = {
    '打者': {'三振': ('三振が多い', '三振が少ない'), '四死球': ('四球が多い', '四球が少ない'),
             '本塁打': ('本塁打が多い', '本塁打が少ない'), '二三塁打': ('長打が多い', '長打が少ない'),
             '単打': ('単打が多い', '単打が少ない')},
    '投手': {'奪三振': ('奪三振が多い', '奪三振が少ない'), '与四死球': ('四球が多い', '制球が良い'),
             '被本塁打': ('被本塁打が多い', '被本塁打が少ない'), '球速': ('速球が速い', '球速が遅め'),
             '速球の割合': ('速球が多い', '速球が少ない'), '曲がる球の割合': ('変化球が多い', '変化球が少ない')},
}


def _cluster_name(z: pd.Series, kind: str) -> str:
    """クラスターの中心（標準化した値）の大きい特徴2つから名前を付ける（例: 本塁打が多い・三振が多い）"""
    top = z.abs().sort_values(ascending=False).index[:2]
    return '・'.join(_WORDS[kind][c][0 if z[c] > 0 else 1] for c in top)


# ============================================================
# 特徴量
# ============================================================
def _player_features(t: pd.DataFrame, src: pd.DataFrame | None, lg: np.ndarray, model: dict,
                     rates: dict | None = None) -> pd.DataFrame:
    """
    打席 t に、src（t を含まない打席）から計算した打者・投手の割合とクラスターを付ける。
    rates = {'b': (割合, 打席数), 'p': (割合, 打席数)} を渡すと src からの計算を省く（予測のとき）
    """
    out = {}
    rate = {}
    pbat = model.get('pitcher_bat')
    for role, col in (('b', '打者ID'), ('p', '投手ID')):
        r, n = (rates[role] if rates is not None
                else _rates(src, col, lg, pbat if role == 'b' else None, model.get(f'past_{role}')))
        m = r.reindex(t[col]).to_numpy(copy=True)   # pandas 3 の to_numpy() は書き込み不可のことがある
        miss = np.isnan(m).any(axis=1)
        m[miss] = lg
        if role == 'b' and pbat is not None:   # 打席のない投手が打つときは投手の打撃の平均
            m[miss & t[col].isin(list(pbat[2])).to_numpy()] = pbat[1]
        rate[role] = pd.DataFrame(m, columns=EVENTS, index=t.index)
        for i, e in enumerate(EVENTS):
            out[f'b_{e}' if role == 'b' else f'p_{e}'] = m[:, i]
        out[f'{role}_n'] = np.log1p(n.reindex(t[col]).fillna(0).to_numpy())
    X = pd.DataFrame(out, index=t.index)
    l5 = rate['b'].to_numpy() * rate['p'].to_numpy() / lg
    l5 = l5 / l5.sum(axis=1, keepdims=True)
    for i, e in enumerate(EVENTS):
        X[f'l5_{e}'] = np.log(l5[:, i])
    # クラスター（この打席の割合から決める）
    cb, cp = model['cluster_b'], model['cluster_p']
    xb = _batter_cluster_x(rate['b'])
    xp = _pitcher_cluster_x(rate['p'].set_axis(t['投手ID'].to_numpy()), model['pitch_profile'], model['pitch_fill'])
    bc = cb['km'].predict(cb['scaler'].transform(xb))
    pc = cp['km'].predict(cp['scaler'].transform(xp))
    for k in range(cb['k']):
        X[f'bc{k}'] = (bc == k).astype(int)
    for k in range(cp['k']):
        X[f'pc{k}'] = (pc == k).astype(int)
    return X


def _context_features(t: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=t.index)
    X['outs'] = t['アウト'].astype(int)
    for i, r in enumerate(RUNNER_LABEL):
        X[f'run{i}'] = (t['ri'] == i).astype(int)
    X['home'] = t['home'].astype(int)
    known = t['打者_打席'].notna() & t['投手_腕'].notna()
    X['same'] = np.where(known, (t['打者_打席'] == t['投手_腕']).astype(float), 0.5)
    X['b_left'] = (t['打者_打席'] == '左').astype(int)
    X['p_left'] = (t['投手_腕'] == '左').astype(int)
    return X


# ============================================================
# 学習
# ============================================================
def make_classifier(kind: str):
    """
    結果7種類の確率を出す分類器。kind は ML_MODELS のキー
      gb   : 勾配ブースティング（HistGradientBoostingClassifier。アプリの既定）
      logit: 多項ロジスティック回帰（特徴量を標準化。いちばん単純で、係数で説明できる）
      rf   : ランダムフォレスト（決定木 200 本の平均。葉の最小打席 100）
      mlp  : ニューラルネットワーク（多層パーセプトロン 64→32、特徴量を標準化、検証用データで早期終了）
    """
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == 'gb':
        return HistGradientBoostingClassifier(**GB_PARAMS)
    if kind == 'logit':
        return Pipeline([('sc', StandardScaler()), ('m', LogisticRegression(C=1.0, max_iter=2000))])
    if kind == 'rf':
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=100, max_features='sqrt',
                                      n_jobs=-1, random_state=0)
    if kind == 'mlp':
        return Pipeline([('sc', StandardScaler()),
                         ('m', MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=512,
                                             learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                                             validation_fraction=0.1, n_iter_no_change=5, random_state=0))])
    raise ValueError(f'未知のモデル: {kind}')


def fit_classifier(kind: str, X: pd.DataFrame, y: pd.Series, sw: pd.Series):
    """打席ごとの重み sw（過去シーズンは軽く）を付けて学習する"""
    clf = make_classifier(kind)
    if hasattr(clf, 'steps'):
        clf.fit(X, y, m__sample_weight=np.asarray(sw))
    else:
        clf.fit(X, y, sample_weight=np.asarray(sw))
    return clf


def build_ml_model(df_runs: pd.DataFrame, df_players: pd.DataFrame | None, re24: pd.DataFrame,
                   dre: pd.Series | None = None, past: pd.DataFrame | None = None,
                   past_decay: float = PAST_DECAY, past_runs: pd.DataFrame | None = None,
                   models: tuple = ('gb',), year_now: int = SEASON_NOW) -> dict:
    """
    df_runs: calc_runs_after の出力（学習に使う試合。アプリではレギュラーシーズン全試合）
    re24: 同じ試合の RE24（期待得点の基準と ΔRE の計算に使う）
    dre: 打席ごとの ΔRE（validate.add_targets の dRE。None ならここで計算する）
    past: 過去シーズンの集計（past_data.py の season_stats.csv）。選手の割合に過去の打席を重み past_decay^(年の差) で足す
    past_runs: 過去シーズンの全打席（past_data.py の past_runs.csv.gz）。学習データに重み past_decay^(年の差) で加える（2026-12-17）。
               過去の打席の特徴量（選手の割合）は、その年を除いた打席（今季＋ほかの過去の年）から計算する（その打席自身を使わない）。
               re24 は過去を含めたものを渡す
    year_now: 重みの基準の年（df_runs の年）。開幕前の予測では 2025（2023〜2025年だけで学習する）
    """

    d = prepare_pa(df_runs, df_players)
    d['dRE'] = (dre.reindex(d.index) if dre is not None else _delta_re(df_runs, re24).reindex(d.index))
    lg = d['ev'].value_counts(normalize=True).reindex(EVENTS).fillna(0).to_numpy()

    # クラスター（学習データ全体の選手の割合で学習する）
    model = {'lg': lg, 'pitch_profile': _pitch_profile(df_players)}
    model['past_b'] = past_event_counts(past, '打者', EVENTS, lg, past_decay, year_now) if past is not None else None
    model['past_p'] = past_event_counts(past, '投手', EVENTS, lg, past_decay, year_now) if past is not None else None
    model['pitcher_bat'] = _pitcher_batting(d, lg)
    rb, nb = _rates(d, '打者ID', lg, model['pitcher_bat'], model['past_b'])
    rp, npp = _rates(d, '投手ID', lg, past=model['past_p'])
    prof = model['pitch_profile'].reindex(rp.index)
    model['pitch_fill'] = prof.median().fillna(pd.Series({'球速': 145.0, '速球の割合': 0.5, '曲がる球の割合': 0.25}))
    model['cluster_b'] = _fit_cluster(_batter_cluster_x(rb), nb, '打者')
    model['cluster_p'] = _fit_cluster(_pitcher_cluster_x(rp, model['pitch_profile'], model['pitch_fill']), npp, '投手')

    # out-of-fold の特徴量で学習
    gids = np.array(sorted(d['gid'].unique()))
    fold_of = dict(zip(gids, np.random.default_rng(0).integers(0, N_FOLDS, len(gids))))
    fold = d['gid'].map(fold_of)
    parts = [_player_features(d[fold == f], d[fold != f], lg, model) for f in range(N_FOLDS)]
    X = pd.concat([pd.concat(parts).loc[d.index], _context_features(d)], axis=1)
    y, sw = d['y'], pd.Series(1.0, index=d.index)
    d['_w'] = 1.0
    pool, n_past = d, 0
    if past_runs is not None and not past_runs.empty:
        dp = prepare_pa(past_runs, df_players)
        dp['dRE'] = _delta_re(past_runs, re24).reindex(dp.index)
        dp['_w'] = year_weights(dp, past_decay, year_now)
        xs = []
        for yr, t in dp.groupby('年'):
            # その年の打席は、その年を除いた過去の集計で特徴量を作る（打席自身の結果が特徴量に入らないように）
            st_y = past[past['年'] != yr] if past is not None else None
            m_y = dict(model, past_b=past_event_counts(st_y, '打者', EVENTS, lg, past_decay, year_now) if st_y is not None else None,
                       past_p=past_event_counts(st_y, '投手', EVENTS, lg, past_decay, year_now) if st_y is not None else None)
            xs.append(pd.concat([_player_features(t, d, lg, m_y), _context_features(t)], axis=1))
        Xp = pd.concat(xs).loc[dp.index][X.columns]
        X = pd.concat([X, Xp], ignore_index=True)
        y = pd.concat([y, dp['y']], ignore_index=True)
        sw = pd.concat([sw, dp['_w']], ignore_index=True)
        pool, n_past = pd.concat([d, dp], ignore_index=True), len(dp)
    # 分類器（models に複数あれば全部学習する。予測の既定は先頭のモデル）
    clfs = {k: fit_classifier(k, X, y, sw) for k in models}
    clf = clfs[models[0]]

    # 状況 × 結果 の平均 ΔRE（なければ結果だけの平均。過去シーズンは重み付き）
    pv = pool.dropna(subset=['dRE']).assign(_wd=lambda x: x['_w'] * x['dRE'])
    g3 = pv.groupby(['アウト', 'ri', 'ev'])
    v = g3['_wd'].sum() / g3['_w'].sum()
    v_ev = pv.groupby('ev')['_wd'].sum() / pv.groupby('ev')['_w'].sum()
    value = np.array([[[v.get((o, r, e), v_ev.get(e, 0.0)) for e in EVENTS] for r in range(8)] for o in range(3)])

    model.update({'clf': clf, 'clfs': clfs, 'columns': list(X.columns), 'value': value, 're24': re24,
                  'rates': {'b': (rb, nb), 'p': (rp, npp)},
                  'cluster_b_of': _assign(model, rb, 'b'), 'cluster_p_of': _assign(model, rp, 'p'),
                  'n_pa': len(d), 'n_pa_past': n_past})
    return model


def _assign(model: dict, r: pd.DataFrame, role: str) -> pd.Series:
    """学習データ全体の割合での各選手のクラスター（表示用）"""
    if role == 'b':
        c, x = model['cluster_b'], _batter_cluster_x(r)
    else:
        c, x = model['cluster_p'], _pitcher_cluster_x(r, model['pitch_profile'], model['pitch_fill'])
    return pd.Series(c['km'].predict(c['scaler'].transform(x)), index=r.index)


def _delta_re(df_runs: pd.DataFrame, re24: pd.DataFrame) -> pd.Series:
    """打席ごとの ΔRE = RE(次の打席の状況) − RE(この打席の状況) + この打席で入った得点（validate.add_targets と同じ）"""
    df = df_runs
    ri = df['ランナー'].fillna('').map(RUNNER_MAP).fillna(0).astype(int)
    arr = re24.values
    re = pd.Series([arr[o, r] if 0 <= o <= 2 else np.nan for o, r in zip(df['アウト'].astype(int), ri)],
                   index=df.index)
    grp = [df['game_id'].astype(str), df['イニング']]
    nxt_re = re.groupby(grp, sort=False).shift(-1)
    nxt_runs = df['runs_after'].groupby(grp, sort=False).shift(-1)
    return nxt_re.fillna(0) - re + (df['runs_after'] - nxt_runs.fillna(0))


# ============================================================
# 予測
# ============================================================
def predict_proba_frame(model: dict, t: pd.DataFrame, kind: str | None = None) -> np.ndarray:
    """prepare_pa と同じ列を持つ打席の表 t の、結果7種類の確率（学習データ全体の割合を使う）。kind でモデルを選ぶ"""
    X = pd.concat([_player_features(t, None, model['lg'], model, model['rates']), _context_features(t)], axis=1)
    clf = model['clfs'][kind] if kind else model['clf']
    return clf.predict_proba(X[model['columns']])


def matchup_table(model: dict, batter_id, pitcher_id, home: bool, bats=None, arm=None) -> pd.DataFrame:
    """
    打者 × 投手の 24 場面（アウト × 走者）の打席の表を作る（predict_proba_frame に渡す形）。
    bats: 打者のこの打席の側（右/左）、arm: 投手の腕（右/左）
    """
    rows = [{'打者ID': normalize_player_id(batter_id), '投手ID': normalize_player_id(pitcher_id),
             'アウト': o, 'ri': r, 'home': int(home), '打者_打席': bats, '投手_腕': arm}
            for o in range(3) for r in range(8)]
    return pd.DataFrame(rows)


def apply_form(prob: np.ndarray, batter_form: str = '普通', pitcher_form: str = '普通') -> np.ndarray:
    """調子: 出塁する結果の確率を打者は ×(1 ± FORM_RATE)、投手は逆向きに掛ける（game_sim.pa_probs と同じ）"""
    f = (1 + FORM_RATE * FORM_SIGN.get(batter_form, 0)) * (1 - FORM_RATE * FORM_SIGN.get(pitcher_form, 0))
    if f == 1:
        return prob
    on = np.minimum(prob[:, ON_BASE].sum(axis=1) * f, 0.95)[:, None]
    p = prob.copy()
    p[:, ON_BASE] = prob[:, ON_BASE] / prob[:, ON_BASE].sum(axis=1, keepdims=True) * on
    p[:, ~ON_BASE] = prob[:, ~ON_BASE] / prob[:, ~ON_BASE].sum(axis=1, keepdims=True) * (1 - on)
    return p


def predict_24(model: dict, batter_id, pitcher_weights: dict, home: bool, hands: dict,
               batter_form: str = '普通', pitcher_form: str = '普通') -> pd.DataFrame:
    """
    打者 × 投手（pitcher_weights = {投手ID: 重み}。相手チームの投手全体なら登板の多さで重み付け）の
    24 場面について、結果7種類の確率と、機械学習の期待得点を返す。
    hands: {'bats': {打者ID: 右/左/両}, 'arm': {投手ID: 右/左}}
    """
    bid = normalize_player_id(batter_id)
    pids = list(pitcher_weights)
    w = np.array([pitcher_weights[p] for p in pids], dtype=float)
    w = w / w.sum() if w.sum() > 0 else np.full(len(pids), 1 / max(len(pids), 1))
    tables = []
    for pid in pids:   # 投手ごとの 24 場面をまとめて1回で予測する
        arm = hands['arm'].get(normalize_player_id(pid))
        bats = hands['bats'].get(bid)
        if bats == '両':
            bats = {'右': '左', '左': '右'}.get(arm)
        tables.append(matchup_table(model, bid, pid, home, bats, arm))
    p_all = predict_proba_frame(model, pd.concat(tables, ignore_index=True)).reshape(len(pids), 24, len(EVENTS))
    prob = (p_all * w[:, None, None]).sum(axis=0)
    prob = apply_form(prob, batter_form, pitcher_form)
    val = model['value'].reshape(24, len(EVENTS))
    re24 = model['re24'].values.reshape(24)
    out = pd.DataFrame(prob, columns=[EVENT_LABEL[e] for e in EVENTS])
    out.insert(0, 'アウト', [o for o in range(3) for _ in range(8)])
    out.insert(1, 'ランナー', [RUNNER_LABEL[r] for _ in range(3) for r in range(8)])
    out['得点価値'] = (prob * val).sum(axis=1)
    out['基礎RE24'] = re24
    out['機械学習の期待得点'] = re24 + out['得点価値']
    return out


def cluster_of(model: dict, role: str, player_id) -> dict | None:
    """選手のクラスター（番号・名前・中心の値）"""
    s = model['cluster_b_of'] if role == '打者' else model['cluster_p_of']
    c = model['cluster_b'] if role == '打者' else model['cluster_p']
    pid = normalize_player_id(player_id)
    if pid not in s.index:
        return None
    k = int(s[pid])
    return {'番号': k, '名前': c['centers'].loc[k, '名前'], 'k': c['k']}
