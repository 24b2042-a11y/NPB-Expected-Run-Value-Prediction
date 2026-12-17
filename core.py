"""
core.py — RE24 計算・予測ロジック（Streamlit / Colab 共通）
"""
import os, re, glob, unicodedata
import numpy as np
import pandas as pd

RUNNER_MAP = {
    '':       0, '走者なし': 0,
    '1塁':    1, '2塁':    2, '3塁':    3,
    '1,2塁':  4, '1,3塁':  5, '2,3塁':  6,
    '満塁':   7,
}
RUNNER_LABEL = ['走者なし', '1塁', '2塁', '3塁', '1,2塁', '1,3塁', '2,3塁', '満塁']
# wOBA の係数（BB=敬遠を除く四球、HBP=死球、S=単打、D=二塁打、T=三塁打、HR=本塁打）
#   MLB: 以前使っていた MLB の係数（The Book / FanGraphs の代表値）
#   NPB2026: 2026年 NPB レギュラーシーズンの一球速報から算出（core.compute_woba_weights、2026-11-26）
#     各結果の得点価値 = その結果の打席の ΔRE（RE24 の変化 + 入った得点）の平均
#     係数 = (結果の得点価値 − 凡退の得点価値 −0.231) × wOBA スケール 1.344
#     wOBA スケール = リーグ出塁率 0.306 ÷（スケール前のリーグ wOBA）… リーグ平均 wOBA が出塁率と同じになるように調整
WOBA_W_MLB     = dict(BB=0.70, HBP=0.73, S=0.89, D=1.27, T=1.61, HR=2.10)
WOBA_W_NPB2026 = dict(BB=0.726, HBP=0.735, S=0.889, D=1.360, T=1.858, HR=2.164)
WOBA_W         = WOBA_W_NPB2026   # アプリ・検証で使う係数
RE_SCORE     = re.compile(r'\S+\s+(\d+)-(\d+)\s+\S+')
# scraper.py が _details.csv に追加した列（2026-11〜）。calc_runs_after で引き継ぐ
DETAIL_EXTRA_COLS = ['打者ID', '投手名', '投手ID', '攻撃']

# レギュラーシーズン以外の試合（スポナビの試合ID）。RE24 などはレギュラーシーズンだけで計算する
# （検証の設計: レギュラーシーズンで学習 → ポストシーズンでテスト。研究計画ドキュメント参照）
ALLSTAR_IDS = {2021039499, 2021039500}
POSTSEASON_IDS = {
    2021039474, 2021039475,                          # CS 1st セ（巨人 vs DeNA）
    2021039477, 2021039478, 2021039479,              # CS 1st パ（西武 vs 日本ハム）
    2021039480, 2021039481, 2021039482, 2021039483,  # CS ファイナル セ（阪神 vs DeNA）
    2021039486, 2021039487, 2021039488,              # CS ファイナル パ（ソフトバンク vs 日本ハム）
    2021039492, 2021039493, 2021039494, 2021039495,  # 日本シリーズ（DeNA vs ソフトバンク）
}
NON_REGULAR_IDS = ALLSTAR_IDS | POSTSEASON_IDS


def is_regular_season(game_id) -> bool:
    """レギュラーシーズンの試合か（オールスター・ポストシーズンでない）"""
    try:
        return int(game_id) not in NON_REGULAR_IDS
    except (TypeError, ValueError):
        return True


def find_last_score(body) -> re.Match | None:
    """
    本文の中の「最後の」得点表記（例: 広 3-5 ロ）を返す。
    1打席の本文に得点が2回書かれることがある（例: 「暴投 広 3-4 ロ … タイムリー 広 3-5 ロ」）。
    以前は最初の表記だけを読んでいたため、7試合でスコアボードと得点が合わなかった。
    """
    ms = list(RE_SCORE.finditer(str(body)))
    return ms[-1] if ms else None

# ============================================================
# 試合日（data/games.csv）と試合の並び順（2026-11-26）
#   雨天中止の振替試合は、試合ID が元の日程とは離れた大きい番号（2021042970〜 など）になる。
#   そのため「直近の試合」「シーズンの後半」などの並びは試合ID ではなく試合日で決める。
#   games.csv の列: 試合ID, 日付（YYYY-MM-DD）, ビジター, ホーム
# ============================================================
GAMES_COLUMNS = ['試合ID', '日付', 'ビジター', 'ホーム']


def attach_game_dates(df: pd.DataFrame, df_games: pd.DataFrame | None) -> pd.DataFrame:
    """打席データ（game_id の列がある DataFrame）に試合日の列 '日付'（YYYY-MM-DD）を付ける"""
    df = df.copy()
    if df_games is None or df_games.empty or '日付' not in df_games.columns:
        df['日付'] = None
        return df
    dates = dict(zip(df_games['試合ID'].astype(str), df_games['日付'].astype(str)))
    df['日付'] = df['game_id'].astype(str).map(dates)
    return df


def game_order(df: pd.DataFrame) -> pd.Series:
    """
    各行の試合の並び順（試合日 → 試合ID の順に 0, 1, 2, …）を返す。
    '日付' の列がない・空の試合は、試合ID の順で日付のある試合の後ろに並ぶ（以前と同じ ID 順）。
    """
    gid = df['game_id'].astype(int)
    date = df['日付'] if '日付' in df.columns else pd.Series(None, index=df.index, dtype=object)
    games = (pd.DataFrame({'gid': gid.to_numpy(), '日付': date.to_numpy()})
             .drop_duplicates('gid').sort_values(['日付', 'gid'], na_position='last'))
    rank = pd.Series(np.arange(len(games)), index=games['gid'].to_numpy())
    return gid.map(rank)


# 球団の正式名称（カード表記）→ 状況別データの区分名に統一するマッピング
# ※ raw 側は normalize_team_name 内で NFKC 正規化してから照合するため、
#   key は半角/全角どちらの表記が来ても拾えるよう半角で統一しておく。
#   target（df_woba 側 = nf3 の区分名）は現地サイトの表記に合わせて
#   全角/半角どちらも吸収できるように候補を複数持たせる。
TEAM_NAME_MAP = [
    ('広島',     '広島'),
    ('中日',     '中日'),
    ('ロッテ',   'ロッテ'),
    ('西武',     '西武'),
    ('オリックス', 'オリックス'),
    ('楽天',     '楽天'),
    ('ソフトバンク', 'ソフトバンク'),
    ('日本ハム', '日本ハム'),
    ('読売',     '巨人'),
    ('巨人',     '巨人'),
    ('阪神',     '阪神'),
    ('DeNA',     'ＤｅＮＡ'),
    ('横浜',     'ＤｅＮＡ'),
    ('ヤクルト', 'ヤクルト'),
]

# nf3 側（df_woba の区分名）は表記が揺れることがあるため、実際に照合する際は
# 双方を NFKC 正規化してから比較する。ここでは normalize_team_name の出力を
# 「正規化済みの代表表記」に統一するための逆引き（正規化後 → 代表表記）も用意する。
_TEAM_CANONICAL = {
    unicodedata.normalize('NFKC', target): target
    for _key, target in TEAM_NAME_MAP
}


def normalize_name(s) -> str:
    """
    選手名・球団名などの表記ゆれを吸収するための共通正規化関数。
    - NFKC 正規化（全角英数字/記号 → 半角、互換文字の統一など）
    - 空白（半角・全角・タブ等）の除去
    - 中黒（・）の除去（外国人選手名の表記ゆれ対策）
    """
    if s is None:
        return ''
    s = unicodedata.normalize('NFKC', str(s))
    s = re.sub(r'[\s　]', '', s)
    s = s.replace('・', '')
    return s


def normalize_team_name(raw: str | None) -> str | None:
    """カードの長い球団名を状況別データの区分名（短縮名）に変換する"""
    if not isinstance(raw, str) or not raw:
        return None
    # 過去成績の「阪　神」「読　売」のように間に空白が入る表記もあるので、空白は除いてから照合する
    s = re.sub(r'\s', '', unicodedata.normalize('NFKC', raw))
    for key, target in TEAM_NAME_MAP:
        if unicodedata.normalize('NFKC', key) in s:
            # target を正規化した「代表表記」に統一して返す
            return _TEAM_CANONICAL.get(unicodedata.normalize('NFKC', target), target)
    return raw


# ============================================================
# 本文テキストから打席結果を判定するためのキーワードパターン
# 優先順位が重要：長打（二塁打/三塁打/本塁打）を単打より先に判定し、
# 「ツーベース」「スリーベース」等の表記ゆれにも対応する。
# けん制・投手交代・代打/代走・守備変更などの前置きノイズ文言には
# これらのキーワードが含まれないことをサンプルデータで確認済み。
# ============================================================
RESULT_PATTERNS = [
    ('HR',  re.compile(r'本塁打|ホームラン')),
    ('3B',  re.compile(r'三塁打|スリーベース')),
    ('2B',  re.compile(r'二塁打|ツーベース')),
    ('IBB', re.compile(r'敬遠')),
    ('BB',  re.compile(r'四球|フォアボール')),
    ('HBP', re.compile(r'死球|デッドボール')),
    ('SO',  re.compile(r'三振|振り逃げ')),
    ('1B',  re.compile(r'ヒット|安打')),
    # バント・スクイズ（2026-11-26 追加。「バント」を含むだけで犠打にしていたため、失敗も犠打になっていた）
    #   2ストライクからのバント失敗（スリーバント失敗）は三振、送りバント失敗・バントの凡打・併殺は凡退、
    #   セーフティバント・プッシュバントで一塁に生きたら単打（失策・野選なら凡退扱い）、
    #   スクイズ成功は犠打（野選で打者が生きても犠打）
    ('SO',  re.compile(r'スリーバント[^。]*?失敗')),
    ('SAC', re.compile(r'スクイズを?(?:成功|決め)')),
    ('OUT', re.compile(r'バント[^。]*?(?:失敗|併殺|ダブルプレー|ゴロ|フライ|ライナー)')),
    ('OUT', re.compile(r'(?:セーフティ|プッシュ|ドラッグ)バント[^。]*?(?:失策|エラー|野選|フィルダースチョイス)')),
    ('1B',  re.compile(r'(?:セーフティ|プッシュ|ドラッグ)バント[^。]*?(?:一塁セーフ|出塁)')),
    ('SF',  re.compile(r'犠飛|犠牲フライ')),
    ('SAC', re.compile(r'バント')),
    # 併殺は「ダブルプレー」、失策出塁は「悪送球」「ファンブル」「後逸」などと書かれる（2026-11-26 追加）。
    # 失策での出塁は wOBA の慣例どおり凡退として数える
    ('OUT', re.compile(r'ゴロ|フライ|邪飛|ライナー|失策|エラー|併殺|ダブルプレー|トリプルプレー|悪送球|ファンブル|後逸|落球|野選|フィルダースチョイス|打撃妨害|守備妨害')),
]

# 安打として扱う結果コード
HIT_CODES    = {'1B', '2B', '3B', 'HR'}
# 打数（AB）に含めない結果コード（四球・死球・敬遠・犠打・犠飛）
NON_AB_CODES = {'BB', 'IBB', 'HBP', 'SAC', 'SF'}


# 一球速報の本文には、その打席の動画の見出しが続けて入っていることがある（2026年は約1,500打席）
#   例: 「…レフトフライ 3アウト0:27【8回表】バファローズ・寺西成騎 …4奪三振…!! 2026年3月27日 …」
# 見出しの「奪三振」「安打」などで打席結果を誤判定しないよう、動画の長さ「0:27【」から後ろを取り除く（2026-11-26）
VIDEO_CAPTION = re.compile(r'\d{1,2}:\d{2}【')


def strip_video_caption(text):
    """本文から動画の見出し（「0:27【8回表】…」以降）を取り除く。文字列以外（NaN など）はそのまま返す"""
    if not isinstance(text, str):
        return text
    m = VIDEO_CAPTION.search(text)
    return text[:m.start()].rstrip() if m else text


def classify_result(text) -> str:
    """
    本文テキストから打席結果コードを判定する。
    該当なしの場合は 'UNKNOWN' を返す（打率計算からは除外される）。
    """
    s = strip_video_caption(str(text)) if text is not None else ''
    for code, pattern in RESULT_PATTERNS:
        if pattern.search(s):
            return code
    return 'UNKNOWN'


def _opponent_team_raw(row) -> str | None:
    """
    打者側から見た対戦（相手）球団の生の名前を返す。
    表イニング = アウェイチームが攻撃 → 対戦相手はホーム
    裏イニング = ホームチームが攻撃 → 対戦相手はアウェイ
    """
    if '裏' in str(row.get('イニング', '')):
        return row.get('away_team_raw')
    return row.get('home_team_raw')


def add_result_columns(df_runs: pd.DataFrame) -> pd.DataFrame:
    """
    df_runs（calc_runs_after の出力）に、打席結果・安打判定・打数対象判定・
    対戦球団（正規化済み）の列を追加して返す。
    """
    df = df_runs.copy()
    df['結果']   = df['本文'].apply(classify_result)
    df['is_hit'] = df['結果'].isin(HIT_CODES)
    df['is_ab']  = (~df['結果'].isin(NON_AB_CODES)) & (df['結果'] != 'UNKNOWN')
    # 裏 = ホームの攻撃なので対戦相手はアウェイ（_opponent_team_raw と同じ判定を列で計算）
    is_bottom = df['イニング'].astype(str).str.contains('裏')
    df['対戦球団_raw'] = df['away_team_raw'].where(is_bottom, df['home_team_raw'])
    team_map = {t: normalize_team_name(t) for t in df['対戦球団_raw'].dropna().unique()}
    df['対戦球団']     = df['対戦球団_raw'].map(team_map)
    return df


# ============================================================
# Step 1: DataFrame リストを結合して型を整える
# ============================================================
def concat_details(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    all_df = pd.concat(dfs, ignore_index=True)
    all_df['本文']     = all_df['本文'].map(strip_video_caption)   # 動画の見出しを除く
    all_df['アウト']   = pd.to_numeric(all_df['アウト'],   errors='coerce').fillna(0).astype(int)
    all_df['打席順']  = pd.to_numeric(all_df['打席順'],  errors='coerce').fillna(0).astype(int)
    all_df['打順']    = pd.to_numeric(all_df['打順'],    errors='coerce')
    all_df['ランナー'] = all_df['ランナー'].fillna('')
    return all_df


# ============================================================
# Step 2: イニング残り得点を付与
# ============================================================
def _inning_sort_key(inning_str) -> tuple[int, int]:
    """
    'イニング' 列（例: '1回表', '5回裏'）を試合内の時系列順に並べるための
    ソートキーを返す。(イニング番号, 表=0/裏=1)
    """
    s = str(inning_str)
    m = re.search(r'(\d+)', s)
    num = int(m.group(1)) if m else 0
    tb = 1 if '裏' in s else 0
    return (num, tb)


def calc_runs_after(all_df: pd.DataFrame) -> pd.DataFrame:
    """
    各打席に「その打席からイニング終了までに入った得点（runs_after）」を付ける。

    本文の得点表記（例: 広 3-5 ロ）から両チーム合計の得点を読み、試合の中で時系列（イニング番号→表/裏→打席順）に
    並べて前の打席との差（その打席で入った得点）を出し、半イニングの中で後ろから足し上げる。
    得点表記のない打席は直前の得点のまま（差 0）。各半イニングの起点は、それまでの試合の得点。
    （2026-11-26 に行ごとのループをやめて列の計算に書き直した。結果は以前の実装と同じ）
    """
    if all_df.empty:
        return pd.DataFrame(columns=['game_id', 'イニング', '打席順', '打順', '選手名', 'アウト', 'ランナー', '本文',
                                     'runs_after', 'home_team_raw', 'away_team_raw', *DETAIL_EXTRA_COLS])
    df = all_df.copy()
    for c in ('打順', 'home_team_raw', 'away_team_raw', *DETAIL_EXTRA_COLS):
        if c not in df.columns:
            df[c] = None
    key = df['イニング'].map(_inning_sort_key)
    df['_inn_no'] = key.map(lambda k: k[0])
    df['_inn_tb'] = key.map(lambda k: k[1])
    df = df.sort_values(['game_id', '_inn_no', '_inn_tb', '打席順'], kind='stable').reset_index(drop=True)

    # 本文の最後の得点表記 → 両チーム合計。なければ NaN にして、試合の中で直前の値（最初は 0）で埋める
    def _total(body):
        m = find_last_score(body)
        return int(m.group(1)) + int(m.group(2)) if m else np.nan
    score = df['本文'].fillna('').map(_total)
    cur = score.groupby(df['game_id']).ffill().fillna(0)
    prev = cur.groupby(df['game_id']).shift(1).fillna(0)
    delta = cur - prev

    # 半イニングの中で後ろから累積和
    half = [df['game_id'], df['_inn_no'], df['_inn_tb']]
    df['runs_after'] = delta[::-1].groupby([h[::-1] for h in half]).cumsum()[::-1].astype(int)

    # 半イニング内の home/away は先頭行の値（従来どおり）
    for c in ('home_team_raw', 'away_team_raw'):
        df[c] = df.groupby(half)[c].transform('first')
    cols = ['game_id', 'イニング', '打席順', '打順', '選手名', 'アウト', 'ランナー', '本文',
            'runs_after', 'home_team_raw', 'away_team_raw', *DETAIL_EXTRA_COLS]
    return df[cols].reset_index(drop=True)


# ============================================================
# 選手マスタ（data/players.csv）の結合
# ============================================================
def normalize_player_id(v) -> str | None:
    """
    選手IDを文字列に揃える。CSV 読み込み時に欠損があると 1600123.0 のような
    float になるため、そのままでは players.csv の ID と一致しない。
    """
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip()
    if s.endswith('.0'):
        s = s[:-2]
    return s or None


def attach_player_info(df_runs: pd.DataFrame, df_players: pd.DataFrame | None) -> pd.DataFrame:
    """
    打席データ（calc_runs_after の出力）に、選手マスタから打者・投手の属性を付ける。

    追加する列:
        打者_打        : 打者の登録上の打席（右/左/両）
        打者_打席      : この打席で実際に立った側（右/左）。両打は投手の逆側とみなす
        投手_腕        : 投手の投げ腕（右/左）
        投手_直球球速  : 投手のストレート平均球速（km/h）
        投手_平均球速  : 投手の全球種の加重平均球速（km/h）
        同側対戦       : 打者_打席 == 投手_腕（右対右・左対左）なら True

    打者ID・投手ID の列がない旧形式のデータや、マスタに無い選手は NaN のまま。
    """
    df = df_runs.copy()
    for c in ('打者ID', '投手ID'):
        if c not in df.columns:
            df[c] = None
        df[c] = df[c].apply(normalize_player_id)

    if df_players is None or df_players.empty:
        for c in ('打者_打', '打者_打席', '投手_腕', '投手_直球球速', '投手_平均球速', '同側対戦'):
            df[c] = np.nan
        return df

    pl = df_players.copy()
    pl['選手ID'] = pl['選手ID'].apply(normalize_player_id)
    pl = pl.drop_duplicates('選手ID').set_index('選手ID')

    df['打者_打']       = df['打者ID'].map(pl['打'])
    df['投手_腕']       = df['投手ID'].map(pl['投'])
    df['投手_直球球速'] = df['投手ID'].map(pl['直球_平均球速'])
    df['投手_平均球速'] = df['投手ID'].map(pl['全球種_平均球速'])

    opposite = {'右': '左', '左': '右'}
    df['打者_打席'] = np.where(df['打者_打'] == '両',
                               df['投手_腕'].map(opposite),
                               df['打者_打'])
    df['打者_打席'] = df['打者_打席'].where(df['打者_打席'].isin(['右', '左']))
    known = df['打者_打席'].notna() & df['投手_腕'].notna()
    df['同側対戦'] = (df['打者_打席'] == df['投手_腕']).where(known)
    return df


# ============================================================
# Step 3: RE24 行列を集計
# ============================================================
def build_re24(df_runs: pd.DataFrame, weights: pd.Series | None = None):
    """
    アウト × 走者の 24 場面ごとの runs_after の平均（RE24）と打席数。
    weights（打席ごとの重み。過去シーズンの打席を軽く数えるときに使う。year_weights）を渡すと重み付き平均
    （2026-12-17 に行ごとのループをやめて列の計算に書き直した。重みなしの結果は以前と同じ）
    """
    o = pd.to_numeric(df_runs['アウト'], errors='coerce').fillna(-1).astype(int).to_numpy()
    r = df_runs['ランナー'].map(RUNNER_MAP).fillna(0).astype(int).to_numpy()
    w = np.ones(len(df_runs)) if weights is None else np.asarray(weights, dtype=float)
    y = pd.to_numeric(df_runs['runs_after'], errors='coerce').fillna(0).to_numpy()
    ok = (o >= 0) & (o <= 2) & (r >= 0) & (r <= 7)
    cell = o[ok] * 8 + r[ok]
    re24 = np.bincount(cell, weights=w[ok] * y[ok], minlength=24).reshape(3, 8)
    wsum = np.bincount(cell, weights=w[ok], minlength=24).reshape(3, 8)
    counts = np.bincount(cell, minlength=24).reshape(3, 8).astype(int)

    with np.errstate(invalid='ignore', divide='ignore'):
        re24_avg = np.where(counts >= 5, re24 / np.where(wsum > 0, wsum, 1), np.nan)

    df_re24 = pd.DataFrame(
        re24_avg,
        index=pd.Index([0, 1, 2], name='アウト'),
        columns=pd.Index(RUNNER_LABEL, name='ランナー状態'),
    )
    return df_re24, counts


# ============================================================
# Step 3.5: チーム別・試合別の得点を集計
# ============================================================
def build_team_game_runs(df_runs: pd.DataFrame) -> pd.DataFrame:
    """
    df_runs（calc_runs_after の出力）から、各試合・各チームの総得点を計算する。

    アルゴリズム:
      各半イニングの「先頭打者（打席順=1）」の runs_after は、
      そのイニングの suffix sum なのでイニング総得点そのものになる。
      表イニング → アウェイチームの得点 / 裏イニング → ホームチームの得点
      これを試合ごとに合算するとその試合のチーム総得点になる。

    Returns
    -------
    DataFrame [game_id, team, runs]  team は正規化済みの短縮球団名
    """
    first = df_runs[df_runs['打席順'] == 1].copy()
    if first.empty:
        return pd.DataFrame(columns=['game_id', 'team', 'runs'])

    def _team_raw(row):
        return row['home_team_raw'] if '裏' in str(row['イニング']) else row['away_team_raw']

    first['team_raw'] = first.apply(_team_raw, axis=1)
    first['team']     = first['team_raw'].apply(normalize_team_name)

    grouped = (first.groupby(['game_id', 'team'])['runs_after']
              .sum().reset_index().rename(columns={'runs_after': 'runs'}))
    return grouped


def get_team_avg_runs(df_team_runs: pd.DataFrame, team: str) -> tuple[float | None, int]:
    """
    指定チームの1試合平均得点と集計試合数を返す。
    """
    sub = df_team_runs[df_team_runs['team'] == team]
    if sub.empty:
        return None, 0
    return float(sub['runs'].mean()), len(sub)


def get_team_avg_runs_allowed(df_team_runs: pd.DataFrame, team: str) -> tuple[float | None, int]:
    """
    指定チームの1試合平均失点（＝同じ試合の相手チームの得点）と集計試合数を返す。
    打者の予測と並べて見るのは、相手の攻撃力（得点）ではなく投手・守備の強さ（失点）の方なので、こちらを使う。
    """
    games = df_team_runs.loc[df_team_runs['team'] == team, 'game_id']
    if games.empty:
        return None, 0
    opp = df_team_runs[df_team_runs['game_id'].isin(games) & (df_team_runs['team'] != team)]
    if opp.empty:
        return None, 0
    return float(opp.groupby('game_id')['runs'].sum().mean()), int(opp['game_id'].nunique())


# ============================================================
# Step 3.6: 対戦球団ごとの打率・得点期待値（状況別ではない）
# ============================================================
def build_team_batting_stats(df_runs: pd.DataFrame, min_pa: int = 1) -> pd.DataFrame:
    """
    実際のプレーバイプレー（本文）から、選手×対戦球団ごとの
    打率と得点期待値（状況を問わず runs_after の平均）を集計する。

    打率 = 安打 / 打数（打数 = 打席 - 四球 - 死球 - 敬遠 - 犠打 - 犠飛）
    得点期待値 = その選手がその球団と対戦した全打席の runs_after の平均
                （アウト・ランナー状況では区切らない）

    min_pa 未満の標本は打率・得点期待値を None にする（信頼性が低いため）。
    デフォルトは1打席以上あれば数値を表示する（交流戦のように打席数が
    少ない対戦相手でも実測値が見えるようにするため）。信頼性の判断は
    打席数の列を見て利用側で行うことを想定している。

    Returns
    -------
    DataFrame [選手名, 対戦球団, 打席, 打数, 安打, 打率, 得点期待値]
    """
    df = add_result_columns(df_runs)
    df = df[df['対戦球団'].notna()]

    # _details.csv の選手名は「田中 幹也」のように半角/全角スペース入りで
    # 記録されているが、対戦成績CSV（batter_csv）側は「田中幹也」とスペースなし。
    # また外国人選手名は中黒（・）や全角/半角の表記ゆれもある。
    # df_woba 側の '選手名_key'（normalize_name 適用済み）と完全に同じ正規化
    # ルールを適用しないと突き合わせが一致せず、「対戦データ（nf3）はあるのに
    # 実測データが出ない」という不具合につながるため、ここも normalize_name で揃える。
    df['選手名'] = df['選手名'].astype(str).apply(normalize_name)

    rows = []
    for (batter, team), grp in df.groupby(['選手名', '対戦球団']):
        pa   = len(grp)
        ab   = int(grp['is_ab'].sum())
        hits = int(grp['is_hit'].sum())
        avg  = (hits / ab) if ab > 0 else np.nan
        exp_runs = float(grp['runs_after'].mean())

        enough = pa >= min_pa
        rows.append({
            '選手名':     batter,
            '対戦球団':   team,
            '打席':       pa,
            '打数':       ab,
            '安打':       hits,
            '打率':       round(avg, 3) if (enough and not np.isnan(avg)) else None,
            '得点期待値': round(exp_runs, 3) if enough else None,
        })

    return pd.DataFrame(rows).sort_values(['選手名', '対戦球団']).reset_index(drop=True)


# ============================================================
# Step 3.7: 状況別（アウト×ランナー）の打率・得点期待値
# ============================================================
def build_situational_stats(df_runs: pd.DataFrame, min_pa: int = 5) -> pd.DataFrame:
    """
    実際のプレーバイプレーから、アウト×ランナー状況ごとの
    打率と得点期待値を集計する（対戦球団・選手は問わず全体）。
    既存の build_re24（得点期待値のみ）を打率つきに拡張したもの。

    Returns
    -------
    DataFrame [アウト, ランナー状態, 打席, 打数, 安打, 打率, 得点期待値]
    """
    df = add_result_columns(df_runs)
    df['runner_idx'] = df['ランナー'].map(RUNNER_MAP).fillna(0).astype(int)

    rows = []
    for out in range(3):
        for r_idx, r_label in enumerate(RUNNER_LABEL):
            grp = df[(df['アウト'] == out) & (df['runner_idx'] == r_idx)]
            pa  = len(grp)

            if pa == 0:
                rows.append({
                    'アウト': out, 'ランナー状態': r_label,
                    '打席': 0, '打数': 0, '安打': 0,
                    '打率': None, '得点期待値': None,
                })
                continue

            ab   = int(grp['is_ab'].sum())
            hits = int(grp['is_hit'].sum())
            avg  = (hits / ab) if ab > 0 else np.nan
            exp_runs = float(grp['runs_after'].mean())

            enough = pa >= min_pa
            rows.append({
                'アウト':       out,
                'ランナー状態': r_label,
                '打席':         pa,
                '打数':         ab,
                '安打':         hits,
                '打率':         round(avg, 3) if (enough and not np.isnan(avg)) else None,
                '得点期待値':   round(exp_runs, 3) if enough else None,
            })

    return pd.DataFrame(rows)


# ============================================================
# Step 4: 打者 wOBA テーブルを構築
# ============================================================
def build_batter_woba(df_raw: pd.DataFrame):
    df = df_raw[df_raw['区分種別'] == '対戦相手'].copy()
    df['選手名_key'] = df['選手名'].apply(normalize_name)
    # nf3 側の区分名（対戦相手の球団表記）を、_details.csv 側（プレーバイプレー）
    # の対戦球団表記と同じ「代表表記」に統一する。表記が食い違ったままだと
    # （例: 半角 'DeNA' と全角 'ＤｅＮＡ'）、実測打率・得点期待値のルックアップが
    # 常に空になり「対戦データはあるのに実測データが出ない」という状態になる。
    df['区分名'] = df['区分名'].apply(normalize_team_name)
    df['1B_cnt']    = df['安打'] - df['2B'] - df['3B'] - df['本塁']
    # nf3 の「四球」は敬遠を含む（打席 = 打数+四球+死球+犠打+犠飛 が成り立つ）ので、敬遠を引いてから掛ける
    df['wOBA_num']  = (WOBA_W['BB']  * (df['四球'] - df['敬遠']).clip(lower=0) +
                       WOBA_W['HBP'] * df['死球'] +
                       WOBA_W['S']   * df['1B_cnt'] +
                       WOBA_W['D']   * df['2B'] +
                       WOBA_W['T']   * df['3B'] +
                       WOBA_W['HR']  * df['本塁'])
    df['wOBA_den']  = df['打席'] - df['敬遠'] - df['犠打']
    df['wOBA']      = np.where(df['wOBA_den'] >= 10,
                               df['wOBA_num'] / df['wOBA_den'], np.nan)
    league_avg      = df[df['wOBA_den'] >= 30]['wOBA'].mean()
    # wOBA_num / wOBA_den は対戦相手ごとの wOBA を合計し直すときに使う（validate.py の比較など）
    return (df[['選手名', '選手名_key', '区分名', '球団', '試合', '打席', 'wOBA', 'wOBA_num', 'wOBA_den']].copy(),
            float(league_avg))


# ============================================================
# Step 4.6: 今シーズンの打者成績（通算）
#   対戦相手別の成績（nf3）を、選手×球団ごとに合計してシーズン通算にする。
#   1試合は必ず1つの対戦相手との試合なので、試合数や打席数を合計して構わない。
# ============================================================
SEASON_SUM_COLS = ['試合', '打席', '打数', '得点', '安打', '2B', '3B', '本塁', '塁打', '打点',
                   '盗塁', '盗刺', '犠打', '犠飛', '四球', '敬遠', '死球', '三振', '併殺']


def build_season_batting(batter_df: pd.DataFrame) -> pd.DataFrame:
    """
    all_batters_situational.csv 相当の DataFrame から、選手×球団ごとの
    シーズン成績（打率・出塁率・長打率・OPS・wOBA など）を作る。

    CSVに無い列は飛ばし、打数・塁打が無ければ打席などから補う。
    wOBA は build_batter_woba と同じ式（四球から敬遠を引いて係数を掛け、分母は 打席 − 敬遠 − 犠打）。
    必要な列（打席・安打）が無い場合は空の DataFrame を返す。
    """
    if batter_df is None or batter_df.empty or '区分種別' not in batter_df.columns:
        return pd.DataFrame()

    df = batter_df[batter_df['区分種別'] == '対戦相手'].copy()
    if df.empty or not {'選手名', '打席', '安打'}.issubset(df.columns):
        return pd.DataFrame()
    if '球団' not in df.columns:
        df['球団'] = None

    sum_cols = [c for c in SEASON_SUM_COLS if c in df.columns]
    for c in sum_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    g = (df.groupby(['選手名', '球団'], dropna=False)[sum_cols]
           .sum(min_count=1).reset_index())
    g['選手名_key'] = g['選手名'].apply(normalize_name)

    def col(name):
        return g[name].fillna(0) if name in g.columns else 0

    pa, h = g['打席'].fillna(0), g['安打'].fillna(0)
    b2, b3, hr = col('2B'), col('3B'), col('本塁')
    bb, hbp, sh, sf, ibb = col('四球'), col('死球'), col('犠打'), col('犠飛'), col('敬遠')

    ab = g['打数'] if '打数' in g.columns else (pa - bb - hbp - sh - sf)
    tb = g['塁打'] if '塁打' in g.columns else (h + b2 + 2 * b3 + 3 * hr)
    g['打数'], g['塁打'] = ab, tb

    obp_den = ab + bb + hbp + sf
    with np.errstate(divide='ignore', invalid='ignore'):
        g['打率']   = np.where(ab > 0, h / ab, np.nan)
        g['出塁率'] = np.where(obp_den > 0, (h + bb + hbp) / obp_den, np.nan)
        g['長打率'] = np.where(ab > 0, tb / ab, np.nan)
        g['OPS']    = g['出塁率'] + g['長打率']

        singles = h - b2 - b3 - hr
        num = (WOBA_W['BB'] * (bb - ibb).clip(lower=0) + WOBA_W['HBP'] * hbp + WOBA_W['S'] * singles +
               WOBA_W['D'] * b2 + WOBA_W['T'] * b3 + WOBA_W['HR'] * hr)
        den = pa - ibb - sh
        g['wOBA'] = np.where(den > 0, num / den, np.nan)

    order = ['選手名', '選手名_key', '球団', '試合', '打席', '打数', '得点', '安打', '2B', '3B', '本塁',
             '塁打', '打点', '盗塁', '四球', '敬遠', '死球', '三振', '犠打', '犠飛',
             '打率', '出塁率', '長打率', 'OPS', 'wOBA']
    return (g[[c for c in order if c in g.columns]]
            .sort_values('打席', ascending=False).reset_index(drop=True))


# ============================================================
# Step 7: 選手個人の過去成績（stats_YYYY.csv）を読み込む
# ============================================================
def load_career_stats(stats_dir: str) -> pd.DataFrame:
    """
    data/2023~2025打撃データ/ 内の stats_2023.csv, stats_2024.csv, stats_2025.csv
    を全件結合して返す。ファイルが存在しない年はスキップする。

    列: player_id, 選手名, 年度, 試合, 打席, 打数, 得点, 安打, 二塁打, 三塁打,
        本塁打, 塁打, 打点, 盗塁, 盗塁刺, 四球, 死球, 三振, 併殺打,
        打率, 出塁率, 長打率, 犠打, 犠飛, 所属球団
    """
    files = sorted(glob.glob(os.path.join(stats_dir, 'stats_*.csv')))
    if not files:
        return pd.DataFrame()

    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f, encoding='utf-8-sig')
        except Exception:
            continue

        # ファイル名（例: stats_2024.csv）から年度を推定しておく。
        # CSV内の '年度' 列が欠落している、または一部の行だけ空になっている
        # ケースがあり、それをそのまま結合すると該当年の '年度' が NaN のまま
        # （画面上は None）表示されてしまうため、ファイル名側の年度で補完する。
        m = re.search(r'(\d{4})', os.path.basename(f))
        file_year = int(m.group(1)) if m else None

        if '年度' not in df.columns:
            df['年度'] = file_year
        else:
            df['年度'] = pd.to_numeric(df['年度'], errors='coerce')
            if file_year is not None:
                df['年度'] = df['年度'].fillna(file_year)

        dfs.append(df)

    if not dfs:
        return pd.DataFrame()

    all_stats = pd.concat(dfs, ignore_index=True)
    all_stats['年度'] = all_stats['年度'].astype('Int64')
    # stats_2023.csv に完全に同じ行が重複している選手がいる（リチャード、秋広など4人）
    all_stats = all_stats.drop_duplicates(subset=['選手名', '所属球団', '年度', '試合', '打席']).reset_index(drop=True)
    all_stats['選手名_key'] = all_stats['選手名'].apply(normalize_name)
    all_stats['OPS'] = all_stats['出塁率'] + all_stats['長打率']
    return all_stats


def get_player_career(df_stats: pd.DataFrame, batter_name: str) -> pd.DataFrame:
    """
    指定選手の過去成績を年度昇順で返す。
    """
    if df_stats.empty:
        return pd.DataFrame()
    key = normalize_name(batter_name)
    result = df_stats[df_stats['選手名_key'] == key].sort_values('年度')
    return result


def get_player_current_team(df_stats: pd.DataFrame, batter_name: str) -> str | None:
    """
    最新年度の所属球団を返す。データがなければ None。
    """
    career = get_player_career(df_stats, batter_name)
    if career.empty:
        return None
    return career.iloc[-1]['所属球団']


# ============================================================
# モデル一括構築（DataFrame リストから）
# ============================================================
def build_model_from_dfs(dfs: list[pd.DataFrame], batter_df: pd.DataFrame, stats_dir: str | None = None,
                         df_players: pd.DataFrame | None = None, df_games: pd.DataFrame | None = None,
                         past_stats: pd.DataFrame | None = None, past_runs: pd.DataFrame | None = None):
    """
    dfs: GitHub から読み込んだ _details.csv の DataFrame リスト
    batter_df: 対戦相手別・球場別打撃成績（all_batters_situational.csv 相当）の DataFrame
    stats_dir: 過去3年成績 CSV が入っているディレクトリ（任意）
    df_players: 選手マスタ（data/players.csv）
    df_games: 試合日（data/games.csv）。「直近の試合」などを試合日の順に並べるのに使う
    past_stats: 過去シーズンの集計（data/past/season_stats.csv）。選手の実力の推定に過去の打席も使う
    past_runs: 過去シーズンの全打席（data/past/past_runs.csv.gz）。RE24・係数 k・相性・走者の進み方・機械学習の学習データに使う
               （重み PAST_DECAY^(年の差)。今季だけのもの: 先発・救援の起用、調子、条件別 wOBA、チームの成績）
    """
    # 調子の判定はポストシーズンも含めた直近の試合で行う（オールスターだけ除く）
    dfs_recent = [d for d in dfs if 'game_id' in d.columns and len(d)
                  and int(d['game_id'].iloc[0]) not in ALLSTAR_IDS]
    # オールスター・ポストシーズンは RE24 などの計算から除く
    dfs = [d for d in dfs if 'game_id' not in d.columns or len(d) == 0 or is_regular_season(d['game_id'].iloc[0])]
    if dfs:
        all_df   = concat_details(dfs)
        # calc_runs_after は時間がかかるので、ポストシーズンも含めて1回だけ計算し、レギュラーシーズン分を取り出す
        runs_recent = attach_game_dates(calc_runs_after(concat_details(dfs_recent)), df_games)
        df_runs  = runs_recent[runs_recent['game_id'].map(is_regular_season)].reset_index(drop=True)
        re24_now, counts = build_re24(df_runs)
        re24 = re24_now
        if past_runs is not None and not past_runs.empty:   # RE24 は過去シーズンも重み付きで数える（2026-12-17）
            pooled = pool_runs(df_runs, past_runs)
            re24, counts = build_re24(pooled, year_weights(pooled))
        df_team_runs = build_team_game_runs(df_runs)
        df_team_batting_stats  = build_team_batting_stats(df_runs)
        df_situational_stats   = build_situational_stats(df_runs)
        n_pa     = len(all_df)
        # 打者タイプ × 投手タイプの相性モデル（打者ID・投手ID の列がある新形式のデータのときだけ）
        type_model = (build_type_model(df_runs, df_players, re24, past=past_stats, past_runs=past_runs)
                      if {'打者ID', '投手ID'}.issubset(df_runs.columns) and df_runs['投手ID'].notna().any()
                      else None)
        if type_model is not None:
            # 調子の判定表と、試合シミュレーション用のモデル（game_sim.py）も一緒に作っておく
            from game_sim import build_sim_model   # game_sim は core を import するので、ここで読み込む
            type_model['form'] = build_form_table(runs_recent, type_model)
            type_model['sim'] = build_sim_model(df_runs, df_players, type_model)
            # wOBA の係数の算出結果（表示用）と、条件別 wOBA 用の打席の表
            type_model['woba_weights'] = compute_woba_weights(df_runs, re24_now)
            type_model['pa'] = build_pa_table(runs_recent, df_players, type_model)
            # 機械学習のモデル（ml.py）はアプリで別にキャッシュして作るので、材料だけ持たせておく
            type_model['runs'], type_model['re24'], type_model['players'] = df_runs, re24, df_players
            type_model['re24_now'] = re24_now   # 今季だけの RE24（比較の表示用）
            type_model['yearly'] = build_yearly_stats(df_runs, past_runs)   # 選手成績ページの年度別成績
    else:
        re24 = pd.DataFrame(
            np.full((3, 8), np.nan),
            index=pd.Index([0, 1, 2], name='アウト'),
            columns=pd.Index(RUNNER_LABEL, name='ランナー状態'),
        )
        counts       = np.zeros((3, 8), dtype=int)
        df_team_runs = pd.DataFrame(columns=['game_id', 'team', 'runs'])
        df_team_batting_stats = pd.DataFrame(
            columns=['選手名', '対戦球団', '打席', '打数', '安打', '打率', '得点期待値'])
        df_situational_stats = pd.DataFrame(
            columns=['アウト', 'ランナー状態', '打席', '打数', '安打', '打率', '得点期待値'])
        n_pa         = 0
        type_model   = None

    df_woba, league_avg = build_batter_woba(batter_df)
    df_career = load_career_stats(stats_dir) if stats_dir else pd.DataFrame()

    return (re24, counts, df_woba, league_avg, len(dfs), n_pa, df_career, df_team_runs,
            df_team_batting_stats, df_situational_stats, type_model)


# ============================================================
# Step 8: 打者タイプ × 投手タイプの相性モデル（2026-11-26）
#
#   予測式（足し算の形。検証で乗法型より良かった）
#     補正後期待得点 = RE24[アウト, 走者] + k × (w − リーグ平均wOBA)
#     w = 打者wOBA + (投手の被wOBA − リーグ平均) + 相性[打者タイプ, 投手タイプ]
#   k: 学習データで「打席の得点価値 ΔRE」を (打席の wOBA の値 − リーグ平均) に回帰した係数（2026年で約0.74）
#
#   タイプ（2 × 2 = 4 通りずつ。相性は 4 × 4 = 16 マス）
#     打者: この打席の打席（右/左。両打は投手の逆側）× 長打型/巧打型（ISO が中央値以上なら長打型）
#     投手: 投げ腕（右/左）× 速球派/技巧派（速球の平均球速と奪三振率 K% の z 値の平均が 0 以上なら速球派）
#
#   どれも一球速報（レギュラーシーズン）から計算し、打席の少ない選手・マスはベイズ収縮する
#     打者wOBA = (分子 + 過去の分子 + C_BAT × lg) / (分母 + 過去の分母 + C_BAT)
#     投手の被wOBA = (分子 + 過去の分子 + C_PIT × lg) / (分母 + 過去の分母 + C_PIT)
#     過去の分子・分母 = 2023〜2025年の打席を、1年前 × 0.5、2年前 × 0.25、3年前 × 0.125 の重みで足したもの
#                        （その年のリーグ平均との差で得点環境を補正。past_counts。2026-12-10）
#     相性 = Σ(実際の wOBA 分子 − 期待値) / (Σ分母 + C_MATCH)   期待値 = 打者wOBA + 投手の被wOBA − lg
# ============================================================
C_BAT   = 100   # 打者 wOBA をリーグ平均へ寄せる強さ（打席数）。検証で最良だった値
C_PIT   = 100   # 投手の被 wOBA をリーグ平均へ寄せる強さ
C_MATCH = 300   # タイプ相性を 0 へ寄せる強さ
C_ISO   = 100   # タイプ分類用の ISO をリーグ平均へ寄せる強さ（打数）
C_K     = 70    # タイプ分類用の K% をリーグ平均へ寄せる強さ（対戦打者数）
PAST_DECAY = 0.5   # 過去シーズンの打席の重み: 1年前 × PAST_DECAY、2年前 × PAST_DECAY²…（検証で決める）
SEASON_NOW = 2026  # 今シーズン（過去の打席の重みの基準）


def past_counts(season_stats: pd.DataFrame | None, role: str, lg_now: float,
                decay: float = PAST_DECAY, year_now: int = SEASON_NOW) -> pd.DataFrame:
    """
    過去シーズン（past_data.py の season_stats.csv）の wOBA の分子・分母を、重みとリーグ平均の補正をして選手ごとに合計する。
      重み   = decay ^ (今シーズン − 年)
      分子   = Σ 重み × (wOBA分子 − (その年のリーグ平均 − 今季のリーグ平均) × 分母)   … 得点環境の違いを補正
      分母   = Σ 重み × 分母
    role は '打者' か '投手'。Returns: DataFrame（index = スポナビの選手ID）past_num, past_den
    """
    if season_stats is None or season_stats.empty or decay <= 0:
        return pd.DataFrame(columns=['past_num', 'past_den'])
    s = season_stats
    lg = s[s['役割'] == 'リーグ'].set_index('年')
    lg_y = lg['woba_num'] / lg['woba_den']
    x = s[(s['役割'] == role) & s['スポナビID'].notna() & (s['年'] < year_now)].copy()
    wt = decay ** (year_now - x['年'])
    x['past_den'] = wt * x['woba_den']
    x['past_num'] = wt * (x['woba_num'] - (x['年'].map(lg_y) - lg_now) * x['woba_den'])
    x['id'] = x['スポナビID'].map(normalize_player_id)
    return x.groupby('id')[['past_num', 'past_den']].sum()


def past_event_counts(season_stats: pd.DataFrame | None, role: str, events: list[str], lg_now: np.ndarray,
                      decay: float = PAST_DECAY, year_now: int = SEASON_NOW) -> pd.DataFrame:
    """
    過去シーズンの結果の数（三振・凡退・四死球・単打…）を、重み decay^(年の差) を掛けて選手ごとに合計する（ml.py・game_sim.py 用）。
    得点環境の違いは、結果ごとに「今季のリーグの割合 / その年のリーグの割合」を掛けてから、打席数が変わらないように割合を戻して補正する。
    Returns: DataFrame（index = スポナビの選手ID、columns = events）
    """
    if season_stats is None or season_stats.empty or decay <= 0:
        return pd.DataFrame(columns=events, dtype=float)
    s = season_stats
    lg = s[s['役割'] == 'リーグ'].set_index('年')[events]
    lg = lg.div(lg.sum(axis=1), axis=0)
    x = s[(s['役割'] == role) & s['スポナビID'].notna() & (s['年'] < year_now)]
    cnt = x[events].to_numpy(dtype=float)
    adj = cnt * (np.asarray(lg_now)[None, :] / lg.loc[x['年']].to_numpy())
    tot, tot_adj = cnt.sum(axis=1, keepdims=True), adj.sum(axis=1, keepdims=True)
    adj = np.where(tot_adj > 0, adj * tot / np.where(tot_adj > 0, tot_adj, 1), 0.0)
    wt = (decay ** (year_now - x['年'].to_numpy()))[:, None]
    out = pd.DataFrame(adj * wt, columns=events, index=x['スポナビID'].map(normalize_player_id).to_numpy())
    return out.groupby(level=0).sum()


def year_weights(df: pd.DataFrame, decay: float = PAST_DECAY, year_now: int = SEASON_NOW) -> pd.Series:
    """打席ごとの重み: 列「年」があれば decay^(今シーズン − 年)、なければ（今シーズンの打席）1"""
    if '年' not in df.columns:
        return pd.Series(1.0, index=df.index)
    yr = pd.to_numeric(df['年'], errors='coerce').fillna(year_now)
    return pd.Series(np.power(float(decay), (year_now - yr).clip(lower=0)), index=df.index)


def load_past_runs(path: str) -> pd.DataFrame | None:
    """過去シーズンの全打席（past_data.py の past_runs.csv.gz）。なければ None"""
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, encoding='utf-8-sig', dtype={'game_id': str, '打者ID': str, '投手ID': str, 'ランナー': str})


def pool_runs(df_runs: pd.DataFrame, past_runs: pd.DataFrame | None) -> pd.DataFrame:
    """今シーズンの打席と過去シーズンの打席をつなぐ（列「年」で区別。今シーズンは SEASON_NOW）"""
    now = df_runs.copy()
    now['年'] = SEASON_NOW
    if past_runs is None or past_runs.empty:
        return now
    pr = past_runs.copy()
    pr['ランナー'] = pr['ランナー'].fillna('')
    return pd.concat([now, pr], ignore_index=True)
MIN_PA_FOR_THRESHOLD = 100   # タイプの境目（中央値）を決めるときに使う最低打席数・対戦打者数

# 一球速報の打席結果コード → wOBA の分子の重み
WOBA_VALUE = {'BB': WOBA_W['BB'], 'HBP': WOBA_W['HBP'], '1B': WOBA_W['S'],
              '2B': WOBA_W['D'], '3B': WOBA_W['T'], 'HR': WOBA_W['HR']}
FASTBALLS = ('ストレート', 'ツーシーム', 'シュート')


def build_yearly_stats(df_runs: pd.DataFrame, past_runs: pd.DataFrame | None) -> pd.DataFrame:
    """
    年 × 役割（打者・投手）× 選手ID の成績を、プレーバイプレー（2023〜2025年の NPB 公式 ＋ 今シーズンの一球速報）から集計する。
    選手成績ページで「過去3年と今シーズン」を同じ基準で並べるのに使う（2026-12-17）。
    wOBA の係数はどの年も NPB 2026 年の値（WOBA_W）なので、年どうしで比べられる。
    Returns: 年, 役割, 選手ID, 打席, 打数, 安打, 二塁打, 三塁打, 本塁打, 四球（敬遠を含む）, 敬遠, 死球, 三振, woba_num, woba_den
    """
    d = pool_runs(df_runs, past_runs)
    if '結果' not in d.columns:
        d = add_result_columns(d)
    d = add_woba_columns(d)
    r = d['結果']
    d['n_ab'] = (~r.isin(['BB', 'IBB', 'HBP', 'SF', 'SAC', 'UNKNOWN'])).astype(int)
    for k, codes in {'n_h': ['1B', '2B', '3B', 'HR'], 'n_2b': ['2B'], 'n_3b': ['3B'], 'n_hr': ['HR'],
                     'n_bb': ['BB', 'IBB'], 'n_ibb': ['IBB'], 'n_hbp': ['HBP'], 'n_so': ['SO']}.items():
        d[k] = r.isin(codes).astype(int)
    d['n_pa'] = 1
    cols = {'n_pa': '打席', 'n_ab': '打数', 'n_h': '安打', 'n_2b': '二塁打', 'n_3b': '三塁打', 'n_hr': '本塁打',
            'n_bb': '四球', 'n_ibb': '敬遠', 'n_hbp': '死球', 'n_so': '三振', 'woba_num': 'woba_num', 'woba_den': 'woba_den'}
    out = []
    for role, col in (('打者', '打者ID'), ('投手', '投手ID')):
        ids = d[col].map(normalize_player_id)   # 1600123.0 のような float の ID を players.csv の表記に揃える
        x = d[ids.notna()]
        g = x.groupby(['年', ids[ids.notna()].rename('選手ID')])[list(cols)].sum().rename(columns=cols).reset_index()
        g.insert(1, '役割', role)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def batter_years(career: pd.DataFrame, season_rows: pd.DataFrame | None, past_ibb: dict | None = None,
                 year_now: int = SEASON_NOW) -> pd.DataFrame:
    """
    打者の年度別成績（過去の stats_YYYY.csv ＋ 今シーズンの nf3 通算）を1つの表にする（2026-12-17）。
    wOBA はどの年も、今シーズンの成績一覧（build_season_batting）と同じ式・同じ係数（WOBA_W = NPB 2026）で計算し直す:
      wOBA = (0.726×(四球 − 敬遠) + 0.735×死球 + 0.889×単打 + 1.360×二塁打 + 1.858×三塁打 + 2.164×本塁打) / (打席 − 敬遠 − 犠打)
    四球はどの年も敬遠を含む（NPB の成績表・nf3 とも 打席 = 打数 + 四球 + 死球 + 犠打 + 犠飛）。
    敬遠: 今シーズンは nf3 の列、過去の年は past_ibb（{年: 敬遠の数}。プレーバイプレーから数えた数）。
          分からない年は 0 として計算する（その年の wOBA は敬遠の分だけわずかに高めになる）
    """
    rows = []
    if career is not None and not career.empty:
        c = career[career['年度'] < year_now].copy()
        c['敬遠'] = pd.to_numeric(c['年度'], errors='coerce').map(past_ibb or {})
        rows.append(c.rename(columns={'所属球団': '球団'}))
    if season_rows is not None and not season_rows.empty:
        s = season_rows.rename(columns={'2B': '二塁打', '3B': '三塁打', '本塁': '本塁打'}).copy()
        s['年度'] = year_now
        rows.append(s)
    if not rows:
        return pd.DataFrame()
    d = pd.concat(rows, ignore_index=True)
    num = ['試合', '打席', '打数', '安打', '二塁打', '三塁打', '本塁打', '打点', '盗塁', '四球', '敬遠', '死球', '三振',
           '犠打', '犠飛']
    for c in num:
        d[c] = pd.to_numeric(d[c], errors='coerce') if c in d.columns else np.nan
    f = d[num].fillna(0)
    single = f['安打'] - f['二塁打'] - f['三塁打'] - f['本塁打']
    woba_num = (WOBA_W['BB'] * (f['四球'] - f['敬遠']).clip(lower=0) + WOBA_W['HBP'] * f['死球'] + WOBA_W['S'] * single
                + WOBA_W['D'] * f['二塁打'] + WOBA_W['T'] * f['三塁打'] + WOBA_W['HR'] * f['本塁打'])
    den = f['打席'] - f['敬遠'] - f['犠打']
    obp_den = f['打数'] + f['四球'] + f['死球'] + f['犠飛']
    tb = f['安打'] + f['二塁打'] + 2 * f['三塁打'] + 3 * f['本塁打']
    with np.errstate(divide='ignore', invalid='ignore'):
        d['打率'] = np.where(f['打数'] > 0, f['安打'] / f['打数'], np.nan)
        d['出塁率'] = np.where(obp_den > 0, (f['安打'] + f['四球'] + f['死球']) / obp_den, np.nan)
        d['長打率'] = np.where(f['打数'] > 0, tb / f['打数'], np.nan)
        d['wOBA'] = np.where(den > 0, woba_num / den, np.nan)
    d['OPS'] = d['出塁率'] + d['長打率']
    d['球団'] = d['球団'].fillna('').astype(str).str.replace('\u3000', '', regex=False)
    d['年度'] = pd.to_numeric(d['年度'], errors='coerce').astype(int)
    d = d[d['打席'].fillna(0) > 0]   # 打席のない行（守備・代走だけの球団など）は除く
    cols = ['年度', '球団', '試合', '打席', '打数', '安打', '二塁打', '三塁打', '本塁打', '打点', '盗塁',
            '四球', '敬遠', '死球', '三振', '打率', '出塁率', '長打率', 'OPS', 'wOBA']
    return d[cols].sort_values(['年度', '打席'], ascending=[True, False]).reset_index(drop=True)


def pitcher_years(yearly: pd.DataFrame | None, pitcher_id) -> pd.DataFrame:
    """
    投手の年度別成績（build_yearly_stats の投手の行）。プレーバイプレーから数えた被打撃成績（2026-12-17）。
      K% = 三振 / 対戦打者、BB% = 四球（敬遠を含む）/ 対戦打者、被打率 = 被安打 / 打数
      被wOBA = 打者の wOBA と同じ式（係数 NPB 2026）
    """
    if yearly is None or yearly.empty or pitcher_id is None:
        return pd.DataFrame()
    d = yearly[(yearly['役割'] == '投手') & (yearly['選手ID'] == str(pitcher_id))].sort_values('年').copy()
    if d.empty:
        return pd.DataFrame()
    with np.errstate(divide='ignore', invalid='ignore'):
        d['K%'] = d['三振'] / d['打席'] * 100
        d['BB%'] = d['四球'] / d['打席'] * 100
        d['被打率'] = np.where(d['打数'] > 0, d['安打'] / d['打数'], np.nan)
        d['被wOBA'] = np.where(d['woba_den'] > 0, d['woba_num'] / d['woba_den'], np.nan)
    d = d.rename(columns={'年': '年度', '打席': '対戦打者', '安打': '被安打', '本塁打': '被本塁打'})
    return d[['年度', '対戦打者', '被安打', '被本塁打', '三振', '四球', '死球', 'K%', 'BB%', '被打率', '被wOBA']].reset_index(drop=True)


def add_woba_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    打席ごとの wOBA の分子・分母、ISO・K% 用の列を付ける（add_result_columns の後に使う）。
      woba_num: WOBA_W の係数（NPB 2026。四球0.726・死球0.735・単打0.889・二塁打1.360・三塁打1.858・本塁打2.164。敬遠・凡退は 0）
      woba_den: 1（敬遠・犠打と、結果を判定できなかった打席は 0）
    """
    out = df.copy()
    known = out['結果'] != 'UNKNOWN'
    out['woba_num'] = out['結果'].map(WOBA_VALUE).fillna(0.0).where(known, 0.0)
    out['woba_den'] = (known & ~out['結果'].isin(['IBB', 'SAC'])).astype(int)
    out['tb_extra'] = out['結果'].map({'2B': 1, '3B': 2, 'HR': 3}).fillna(0)   # ISO の分子（長打の余分な塁打）
    out['is_so'] = (out['結果'] == 'SO').astype(int)
    out['is_bf'] = known.astype(int)
    return out


def fastball_velocity(pitch_data) -> float | None:
    """
    players.csv の 球種データ（「球種:最高:平均:割合;…」）から速球の平均球速を返す。
    ストレートがあればその平均、なければツーシーム・シュートのうち速い方。
    （ストレートを投げない投手が「技巧派」に入ってしまうのを防ぐ）
    """
    if not isinstance(pitch_data, str) or not pitch_data:
        return None
    velo = {}
    for item in pitch_data.split(';'):
        parts = item.split(':')
        if len(parts) >= 3 and parts[0] in FASTBALLS:
            try:
                velo[parts[0]] = float(parts[2])
            except ValueError:
                pass
    if 'ストレート' in velo:
        return velo['ストレート']
    return max(velo.values()) if velo else None


def _zscore(s: pd.Series, ref: pd.Series) -> pd.Series:
    sd = ref.std()
    return (s - ref.mean()) / sd if sd and sd > 0 else s * 0


def build_type_model(df_runs: pd.DataFrame, df_players: pd.DataFrame | None, re24: pd.DataFrame,
                     c_bat: float = C_BAT, c_pit: float = C_PIT, c_match: float = C_MATCH,
                     use_style: bool = True, past: pd.DataFrame | None = None,
                     past_decay: float = PAST_DECAY, past_runs: pd.DataFrame | None = None) -> dict:
    """
    打席データ（calc_runs_after の出力。レギュラーシーズンのみを渡す）から相性モデルを作る。

    Returns: dict
        lg       : リーグ平均 wOBA（打席加重）
        k        : 足し算の式の係数
        batters  : DataFrame（index=打者ID）打席, wOBA, w（収縮後。投手の打撃は投手の打席の平均へ）, 投手の打撃, ISO, 長打型, 打, 選手名, 球団（2026年の最後の所属）
        pitchers : DataFrame（index=投手ID）対戦打者, 被wOBA, w（収縮後）, K%, 速球, 速球派, 投, 選手名, 球団
        matchup  : DataFrame（index=打者タイプ, columns=投手タイプ）相性（wOBA の差）
        matchup_n: 同じ形の打席数
        params   : 収縮の強さなど
    use_style=False にすると長打型/巧打型・速球派/技巧派を使わず、左右だけの相性になる（検証の比較用）
    past（past_data.py の season_stats.csv）を渡すと、過去シーズンの打席も重み past_decay^(年の差) で数えて
    打者 wOBA・投手の被 wOBA を推定する（過去の打席がない選手は今季の打席だけ）
    past_runs（past_data.py の past_runs.csv.gz）を渡すと、相性と係数 k を過去シーズンの打席も重み past_decay^(年の差) で
    足して計算する（期待値はその年のリーグ平均で補正）。re24 も過去を含めたもの（build_re24 の重み付き）を渡す
    """
    df = add_woba_columns(add_result_columns(df_runs))
    df = attach_player_info(df, df_players)
    df = df[df['打者ID'].notna() & df['投手ID'].notna()]

    lg = float(df['woba_num'].sum() / df['woba_den'].sum())

    # 打者・投手の球団（短縮名）。移籍した選手は最後に出場した試合（試合日の順）の球団にする
    top = df['イニング'].astype(str).str.contains('表')
    raw_names = pd.unique(pd.concat([df['away_team_raw'], df['home_team_raw']]).dropna())
    team_map = {t: normalize_team_name(t) for t in raw_names}
    df['打者球団'] = df['away_team_raw'].where(top, df['home_team_raw']).map(team_map)
    df['守備球団'] = df['home_team_raw'].where(top, df['away_team_raw']).map(team_map)
    df['順'] = game_order(df)
    by_order = df.sort_values('順', kind='stable')
    last_bat_team = by_order.groupby('打者ID')['打者球団'].last()
    last_pit_team = by_order.groupby('投手ID')['守備球団'].last()

    # --- 打者 ---
    b = df.groupby('打者ID').agg(打席=('woba_den', 'sum'), num=('woba_num', 'sum'),
                                ab=('is_bf', 'sum'), tb_extra=('tb_extra', 'sum'),
                                選手名=('選手名', 'first'))
    b['wOBA'] = (b['num'] / b['打席']).where(b['打席'] > 0)
    # 投手の打撃（セ・リーグの DH なしの試合）は、リーグ平均ではなく「投手の打席の平均」へ収縮する（2026-12-03）。
    # 投手 = 投手として対戦した打者数が自分の打席数以上の選手（二刀流で打者として出ている選手は除く）。ml.py・game_sim.py と同じ定義
    bf_as_pitcher = df['投手ID'].value_counts()
    b['投手の打撃'] = b.index.to_series().map(bf_as_pitcher).fillna(0) >= b['打席']
    pb = b[b['投手の打撃']]
    lg_pb = float(pb['num'].sum() / pb['打席'].sum()) if pb['打席'].sum() >= 50 else lg
    prior = np.where(b['投手の打撃'], lg_pb, lg)
    # 過去シーズンの打席（重み付き・リーグ平均の補正済み）を足す（2026-12-10）
    pc = past_counts(past, '打者', lg, past_decay)
    b['過去の打席'] = b.index.to_series().map(pc['past_den']).fillna(0.0)
    past_num = b.index.to_series().map(pc['past_num']).fillna(0.0)
    b['w'] = (b['num'] + past_num + c_bat * prior) / (b['打席'] + b['過去の打席'] + c_bat)
    b['球団'] = b.index.to_series().map(last_bat_team)
    lg_iso = b['tb_extra'].sum() / b['ab'].sum()
    b['ISO'] = (b['tb_extra'] + C_ISO * lg_iso) / (b['ab'] + C_ISO)
    iso_cut = b.loc[b['打席'] >= MIN_PA_FOR_THRESHOLD, 'ISO'].median()
    b['長打型'] = b['ISO'] >= iso_cut

    # --- 投手 ---
    p = df.groupby('投手ID').agg(対戦打者=('woba_den', 'sum'), num=('woba_num', 'sum'),
                                bf=('is_bf', 'sum'), so=('is_so', 'sum'), 選手名=('投手名', 'first'))
    p['被wOBA'] = (p['num'] / p['対戦打者']).where(p['対戦打者'] > 0)
    pc = past_counts(past, '投手', lg, past_decay)
    p['過去の対戦打者'] = p.index.to_series().map(pc['past_den']).fillna(0.0)
    past_num = p.index.to_series().map(pc['past_num']).fillna(0.0)
    p['w'] = (p['num'] + past_num + c_pit * lg) / (p['対戦打者'] + p['過去の対戦打者'] + c_pit)
    lg_k = p['so'].sum() / p['bf'].sum()
    p['K%'] = (p['so'] + C_K * lg_k) / (p['bf'] + C_K)
    if df_players is not None and not df_players.empty:
        pl = df_players.copy()
        pl['選手ID'] = pl['選手ID'].apply(normalize_player_id)
        pl = pl.drop_duplicates('選手ID').set_index('選手ID')
        p['速球'] = p.index.to_series().map(pl['球種データ'].apply(fastball_velocity)) if '球種データ' in pl else np.nan
        p['速球'] = pd.to_numeric(p['速球'], errors='coerce')
        p['投'] = p.index.to_series().map(pl['投'])
        # 球団は一球速報で最後に投げた試合の球団。一球速報で取れないときだけ選手マスタ（現在の所属）
        p['球団'] = p.index.to_series().map(last_pit_team).fillna(p.index.to_series().map(pl['球団']))
        p['選手名'] = p.index.to_series().map(pl['選手名']).fillna(p['選手名'])
        b['打'] = b.index.to_series().map(pl['打'])
        b['選手名'] = b.index.to_series().map(pl['選手名']).fillna(b['選手名'])
    else:
        p['速球'] = np.nan
        p['投'] = None
        p['球団'] = p.index.to_series().map(last_pit_team)
        b['打'] = None
    ref = p[p['bf'] >= MIN_PA_FOR_THRESHOLD]
    zk = _zscore(p['K%'], ref['K%'])
    zv = _zscore(p['速球'], ref['速球'])
    p['速球派'] = pd.concat([zk, zv], axis=1).mean(axis=1, skipna=True) >= 0
    if not use_style:   # 左右だけの相性（全員を「長打型」「速球派」に入れる）
        b['長打型'] = True
        p['速球派'] = True

    # --- 打席ごとのタイプと期待値 ---
    df['打者タイプ'] = batter_type_label(df['打者_打席'], df['打者ID'].map(b['長打型']))
    df['投手タイプ'] = pitcher_type_label(df['投手_腕'], df['投手ID'].map(p['速球派']))
    exp = df['打者ID'].map(b['w']) + df['投手ID'].map(p['w']) - lg
    df['resid'] = df['woba_num'] - df['woba_den'] * exp
    df['_w'] = 1.0
    df['_lg'] = lg
    pool = df
    if past_runs is not None and not past_runs.empty:
        # 過去シーズンの打席（2026-12-17）。タイプは今季の分類（長打型・速球派）を使い、今季に出ていない選手の打席は使わない。
        # 期待値 = 打者wOBA + 投手補正 + (その年のリーグ平均 − 今季のリーグ平均)、重み = past_decay^(年の差)
        px = attach_player_info(add_woba_columns(add_result_columns(past_runs)), df_players)
        px = px[px['打者ID'].notna() & px['投手ID'].notna()].copy()
        lg_y = px.groupby('年')['woba_num'].sum() / px.groupby('年')['woba_den'].sum()
        px['_lg'] = px['年'].map(lg_y)
        px['_w'] = year_weights(px, past_decay)
        px['打者タイプ'] = batter_type_label(px['打者_打席'], px['打者ID'].map(b['長打型']))
        px['投手タイプ'] = pitcher_type_label(px['投手_腕'], px['投手ID'].map(p['速球派']))
        exp_p = px['打者ID'].map(b['w']) + px['投手ID'].map(p['w']) - lg + (px['_lg'] - lg)
        px['resid'] = px['woba_num'] - px['woba_den'] * exp_p
        pool = pd.concat([df, px], ignore_index=True)
    pm = pool.dropna(subset=['打者タイプ', '投手タイプ', 'resid']).copy()
    pm['_wr'], pm['_wd'] = pm['_w'] * pm['resid'], pm['_w'] * pm['woba_den']
    g = pm.groupby(['打者タイプ', '投手タイプ'])
    cell = g['_wr'].sum() / (g['_wd'].sum() + c_match)
    matchup = cell.unstack().reindex(index=BATTER_TYPES, columns=PITCHER_TYPES).fillna(0.0)
    matchup_n = g['_wd'].sum().unstack().reindex(index=BATTER_TYPES, columns=PITCHER_TYPES).fillna(0).round().astype(int)

    # --- 係数 k: 打席ごとの「wOBA の値 − lg」と ΔRE の関係（切片なし回帰）---
    #   収縮後の打者 wOBA に回帰すると、学習データ自身への当てはまりで k が大きく出すぎる（約1.2）ため、
    #   打席の結果そのもの（四球なら 0.70 − lg、凡退なら 0 − lg …）に回帰して「wOBA 1点 = 何点」を求める
    k = _fit_k(pool, re24, pool['woba_num'] - pool['_lg'] * pool['woba_den'], pool['_w'])

    return {'lg': lg, 'k': k, 'batters': b, 'pitchers': p, 'matchup': matchup, 'matchup_n': matchup_n,
            'use_style': use_style,
            'params': {'C_BAT': c_bat, 'C_PIT': c_pit, 'C_MATCH': c_match,
                       'ISO境目': float(iso_cut), 'lg_ISO': float(lg_iso), 'lg_K%': float(lg_k),
                       '投手の打撃wOBA': lg_pb,
                       '過去の重み': past_decay if past is not None else 0.0,
                       '過去の試合の打席': int(len(pool) - len(df))},
            'past': past, 'past_decay': past_decay, 'past_runs': past_runs}


BATTER_TYPES  = ['右打・長打型', '右打・巧打型', '左打・長打型', '左打・巧打型']
PITCHER_TYPES = ['右投・速球派', '右投・技巧派', '左投・速球派', '左投・技巧派']


def batter_type_label(stance, power) -> pd.Series:
    """打席（右/左）と長打型フラグから '右打・長打型' のようなラベルを作る（どちらか不明なら None）"""
    s, pw = pd.Series(stance).reset_index(drop=True), pd.Series(power).reset_index(drop=True)
    lab = s.map({'右': '右打', '左': '左打'}) + '・' + pw.map({True: '長打型', False: '巧打型'})
    lab.index = pd.Series(stance).index
    return lab


def pitcher_type_label(arm, fast) -> pd.Series:
    """投げ腕（右/左）と速球派フラグから '右投・速球派' のようなラベルを作る（どちらか不明なら None）"""
    a, f = pd.Series(arm).reset_index(drop=True), pd.Series(fast).reset_index(drop=True)
    lab = a.map({'右': '右投', '左': '左投'}) + '・' + f.map({True: '速球派', False: '技巧派'})
    lab.index = pd.Series(arm).index
    return lab


def _fit_k(df: pd.DataFrame, re24: pd.DataFrame, x: pd.Series, w: pd.Series | None = None) -> float:
    """ΔRE = RE(次の打席) − RE(この打席) + この打席の得点 を x に回帰した係数（切片なし。w は打席ごとの重み）"""
    d = df.copy()
    d['x'] = x
    d['w'] = 1.0 if w is None else w
    d['runner_idx'] = d['ランナー'].fillna('').map(RUNNER_MAP).fillna(0).astype(int)
    arr = re24.values
    d['RE'] = [arr[o, r] if 0 <= o <= 2 else np.nan for o, r in zip(d['アウト'].astype(int), d['runner_idx'])]
    grp = d.groupby(['game_id', 'イニング'], sort=False)
    nxt_re, nxt_runs = grp['RE'].shift(-1), grp['runs_after'].shift(-1)
    d['dRE'] = nxt_re.fillna(0) - d['RE'] + (d['runs_after'] - nxt_runs.fillna(0))
    d = d.dropna(subset=['dRE', 'x'])
    den = float((d['w'] * d['x'] ** 2).sum())
    return float((d['w'] * d['x'] * d['dRE']).sum() / den) if den > 0 else 0.0


def type_features(df: pd.DataFrame, model: dict, df_players: pd.DataFrame | None) -> pd.DataFrame:
    """
    打席データ（打者ID・投手ID つき）の各打席に、相性モデルの要素を列で付ける。
      tm_打者  : 打者 wOBA（収縮後。学習に出ない打者は lg）
      tm_投手  : 投手補正 = 投手の被 wOBA（収縮後）− lg（学習に出ない投手は 0）
      tm_相性  : 相性[打者タイプ, 投手タイプ]（タイプが分からなければ 0）
      tm_打者タイプ, tm_投手タイプ
    """
    lg, b, p, mt = model['lg'], model['batters'], model['pitchers'], model['matchup']
    d = attach_player_info(df, df_players)
    out = pd.DataFrame(index=df.index)
    out['tm_打者'] = d['打者ID'].map(b['w']).fillna(lg)
    out['tm_投手'] = (d['投手ID'].map(p['w']) - lg).fillna(0.0)
    bt = batter_type_label(d['打者_打席'], d['打者ID'].map(b['長打型']))
    pt = pitcher_type_label(d['投手_腕'], d['投手ID'].map(p['速球派']))
    stacked = mt.stack()
    out['tm_相性'] = [float(stacked.get((x, y), 0.0)) if isinstance(x, str) and isinstance(y, str) else 0.0
                      for x, y in zip(bt, pt)]
    out['tm_打者タイプ'], out['tm_投手タイプ'] = bt, pt
    return out


def type_matchup_ability(model: dict, batter_id, pitcher_weights: dict | None = None,
                         batter_form: str = '普通', pitcher_form: str = '普通',
                         batter_w: float | None = None) -> dict:
    """
    打者の能力 w を、対戦投手（または投手の集まり）に合わせて計算する。
      pitcher_weights: {投手ID: 重み}。1人なら {ID: 1}。None なら投手を考えない（打者だけ）
    返り値: w, 打者wOBA, 投手補正, 相性補正, 打者タイプ（右/左投手それぞれ）, 内訳など
    """
    lg = model['lg']
    b, p, mt = model['batters'], model['pitchers'], model['matchup']
    bid = normalize_player_id(batter_id)
    if bid in b.index:
        brow = b.loc[bid]
        w_b, pa = float(brow['w']), int(brow['打席'])
        power, bats = bool(brow['長打型']), brow.get('打')
        past_pa = float(brow.get('過去の打席', 0.0) or 0.0)
    else:
        w_b, pa, power, bats, past_pa = lg, 0, None, None, 0.0
    if batter_w is not None:   # 条件別 wOBA（conditional_batter_woba）で置き換える
        w_b = float(batter_w)
    # 調子: 好調なら打者 wOBA を FORM_RATE 割増し、不調なら割引き
    w_b *= 1 + FORM_RATE * FORM_SIGN.get(batter_form, 0)
    p_mult = 1 - FORM_RATE * FORM_SIGN.get(pitcher_form, 0)   # 投手が好調なら被 wOBA を割引き

    res = {'打者wOBA': w_b, '打者打席': pa, '打者の過去打席': past_pa, '投手補正': 0.0, '相性補正': 0.0,
           '打者タイプ': None, '投手タイプ': None, '投手': []}
    if not pitcher_weights:
        res['w'] = w_b
        res['打者タイプ'] = _type_for(bats, power, None)
        return res

    tot = sum(pitcher_weights.values())
    p_eff = m_eff = 0.0
    for pid, wt in pitcher_weights.items():
        pid = normalize_player_id(pid)
        wt = wt / tot if tot else 0
        prow = p.loc[pid] if pid in p.index else None
        pe = float(prow['w']) * p_mult - lg if prow is not None else lg * p_mult - lg
        arm = prow['投'] if prow is not None else None
        fast = bool(prow['速球派']) if prow is not None else None
        bt = _type_for(bats, power, arm)
        pt = (pitcher_type_label(pd.Series([arm]), pd.Series([fast])).iloc[0]
              if arm in ('右', '左') and fast is not None else None)
        me = float(mt.loc[bt, pt]) if bt in mt.index and pt in mt.columns else 0.0
        p_eff += wt * pe
        m_eff += wt * me
        res['投手'].append({'投手ID': pid, '重み': wt, '投手補正': pe, '相性補正': me,
                            '打者タイプ': bt, '投手タイプ': pt})
    res['投手補正'], res['相性補正'] = p_eff, m_eff
    res['w'] = w_b + p_eff + m_eff
    if len(res['投手']) == 1:
        res['打者タイプ'], res['投手タイプ'] = res['投手'][0]['打者タイプ'], res['投手'][0]['投手タイプ']
    else:
        types = {x['打者タイプ'] for x in res['投手'] if x['打者タイプ']}
        if len(types) == 1:
            res['打者タイプ'] = types.pop()
        elif bats == '両' and power is not None:
            res['打者タイプ'] = '両打・' + ('長打型' if power else '巧打型')
    return res


def _type_for(bats, power, pitcher_arm) -> str | None:
    """打者の打席（両打は投手の逆側）と長打型フラグからタイプ名"""
    if power is None or bats not in ('右', '左', '両'):
        return None
    stance = {'右': '左', '左': '右'}.get(pitcher_arm) if bats == '両' else bats
    if stance is None:
        stance = '左' if bats == '両' else bats   # 両打で投手不明なら、多い右投手を想定して左打席
    return batter_type_label(pd.Series([stance]), pd.Series([power])).iloc[0]


def team_pitcher_weights(model: dict, team: str) -> dict:
    """相手チームの投手を、学習データの対戦打者数で重み付けした {投手ID: 重み}（team は短縮名）"""
    p = model['pitchers']
    if '球団' not in p:
        return {}
    teams = p['球団'].apply(normalize_team_name)
    sub = p[teams == team]
    return {pid: float(n) for pid, n in sub['対戦打者'].items() if n > 0}


def predict_type_one(re24: pd.DataFrame, model: dict, batter_id, pitcher_weights: dict | None,
                     out: int, runner: str, batter_form: str = '普通', pitcher_form: str = '普通',
                     batter_w: float | None = None) -> dict:
    """1場面の予測（足し算の形）。補正後期待得点 = RE24 + k × (w − lg)。batter_w で打者 wOBA を置き換えられる"""
    base_re = re24.iloc[out, RUNNER_MAP.get(runner, 0)]
    a = type_matchup_ability(model, batter_id, pitcher_weights, batter_form, pitcher_form, batter_w)
    adj = base_re + model['k'] * (a['w'] - model['lg']) if not np.isnan(base_re) else np.nan
    return {'アウト': out, 'ランナー': runner if runner else '走者なし',
            '打者wOBA': round(a['打者wOBA'], 3), '投手補正': round(a['投手補正'], 3),
            '相性補正': round(a['相性補正'], 3), '対戦wOBA予測': round(a['w'], 3),
            '基礎RE24': round(float(base_re), 3) if not np.isnan(base_re) else None,
            '補正後期待得点': round(float(adj), 3) if not np.isnan(adj) else None,
            '打者タイプ': a['打者タイプ'], '投手タイプ': a['投手タイプ'], '打者打席': a['打者打席'],
            '打者の過去打席': a.get('打者の過去打席', 0.0)}


def find_batter_id(model: dict | None, batter_name: str) -> str | None:
    """
    打者名（nf3 の表記）から相性モデルの打者IDを探す。同名の別人（オスナ、マルティネスなど）が
    いる場合は、打席の多い方（＝打者として出ている方）を選ぶ。
    """
    if model is None:
        return None
    b = model['batters']
    key = normalize_name(batter_name)
    hit = b[b['選手名'].apply(normalize_name) == key]
    return hit['打席'].idxmax() if not hit.empty else None


def predict_type_all(re24, model, batter_id, pitcher_weights,
                     batter_form: str = '普通', pitcher_form: str = '普通', batter_w_fn=None) -> pd.DataFrame:
    """全24場面。batter_w_fn(out, runner) を渡すと、場面ごとに打者 wOBA を置き換える（条件別 wOBA）"""
    return pd.DataFrame([predict_type_one(re24, model, batter_id, pitcher_weights, o, r, batter_form, pitcher_form,
                                          batter_w_fn(o, r) if batter_w_fn else None)
                         for o in range(3) for r in RUNNER_LABEL])


# ============================================================
# Step 9: 調子（好調・普通・不調）（2026-11-26）
#
#   判定: 直近の試合（打者 10 試合・投手 5 登板）の wOBA（投手は被 wOBA）が、
#         シーズンの実力（相性モデルの収縮後 wOBA）からどれだけ離れているかを z 値で見る
#           z = (直近の wOBA 分子 − 直近の分母 × シーズンの wOBA) / (WOBA_PA_SD × √直近の分母)
#         打者: z ≥ +1 で好調、z ≤ −1 で不調。投手は向きが逆（被 wOBA が低いほど好調）
#         直近の分母が FORM_MIN_PA 未満なら判定しない（普通）
#   効き方: 好調で打者 wOBA ×(1 + FORM_RATE)、不調で ×(1 − FORM_RATE)。投手は被 wOBA に逆向きで掛ける
#   アプリの既定は「普通」（判定結果は参考として表示し、選んだときだけ使う）
# ============================================================
FORM_LEVELS = ['不調', '普通', '好調']
FORM_SIGN = {'不調': -1, '普通': 0, '好調': 1}
FORM_RATE = 0.10          # 調子による割合補正（ユーザー指定 10〜20% の下限）
FORM_N_GAMES_BAT = 10     # 打者の「直近」= 出場した直近 10 試合
FORM_N_GAMES_PIT = 5      # 投手の「直近」= 直近 5 登板
FORM_MIN_PA = 15          # 判定に必要な最低打席数・対戦打者数
FORM_Z = 1.0              # 好調・不調の境目（z 値）
WOBA_PA_SD = 0.50         # 1打席の wOBA の値の標準偏差（2026年の一球速報で 0.496）


def build_form_table(df_runs: pd.DataFrame, model: dict, as_of_game_id=None) -> dict:
    """
    全打者・全投手の直近の調子を判定する。
      df_runs: calc_runs_after の出力（オールスターは除いて渡す。ポストシーズンは含めてよい）
      as_of_game_id: この試合より前（試合日の順）の試合だけを見る（None なら全試合）
    「直近」は試合日の順（df_runs に '日付' の列があるとき。なければ試合ID の順）。
    Returns: {'打者': DataFrame(index=打者ID), '投手': DataFrame(index=投手ID)}
             列: 直近試合数, 直近打席, 直近wOBA, シーズンwOBA, z, 調子, 最終試合
    """
    df = add_woba_columns(add_result_columns(df_runs))
    for c in ('打者ID', '投手ID'):
        df[c] = df[c].apply(normalize_player_id)
    df['gid'] = df['game_id'].astype(int)
    df['順'] = game_order(df)
    if as_of_game_id is not None:
        cut = df.loc[df['gid'] == int(as_of_game_id), '順']
        df = df[df['順'] < cut.iloc[0]] if len(cut) else df[df['gid'] < int(as_of_game_id)]
    gid_of = dict(zip(df['順'], df['gid']))
    out = {}
    for role, col, n_games, season, sign in (('打者', '打者ID', FORM_N_GAMES_BAT, model['batters']['w'], 1),
                                              ('投手', '投手ID', FORM_N_GAMES_PIT, model['pitchers']['w'], -1)):
        d = df[df[col].notna()]
        last = (d[['順', 'gid', col]].drop_duplicates().sort_values('順')
                .groupby(col).tail(n_games))
        recent = d.merge(last[['gid', col]], on=['gid', col])
        g = recent.groupby(col).agg(直近試合数=('gid', 'nunique'), num=('woba_num', 'sum'),
                                    直近打席=('woba_den', 'sum'), 最終順=('順', 'max'))
        g['最終試合'] = g.pop('最終順').map(gid_of)
        g['直近wOBA'] = (g['num'] / g['直近打席']).where(g['直近打席'] > 0)
        g['シーズンwOBA'] = g.index.to_series().map(season).fillna(model['lg'])
        g['z'] = (g['num'] - g['直近打席'] * g['シーズンwOBA']) / (WOBA_PA_SD * np.sqrt(g['直近打席'].clip(lower=1)))
        zz = sign * g['z']
        g['調子'] = np.where(g['直近打席'] < FORM_MIN_PA, '普通',
                             np.where(zz >= FORM_Z, '好調', np.where(zz <= -FORM_Z, '不調', '普通')))
        out[role] = g.drop(columns=['num'])
    return out


def form_of(form_table: dict | None, role: str, player_id) -> dict | None:
    """判定結果の1行を dict で返す（データがなければ None）"""
    if not form_table:
        return None
    t = form_table.get(role)
    pid = normalize_player_id(player_id)
    if t is None or pid not in t.index:
        return None
    return t.loc[pid].to_dict()



# ============================================================
# Step 10: wOBA の係数の算出と、選手ごとの条件別 wOBA（2026-11-26）
# ============================================================
ERROR_TEXT = re.compile(r'失策|エラー|悪送球|ファンブル|後逸|落球|野選|フィルダースチョイス')


def compute_woba_weights(df_runs: pd.DataFrame, re24: pd.DataFrame) -> dict:
    """
    一球速報（レギュラーシーズン）から wOBA の係数を算出する（Tango の方法）。
      1. 各打席の得点価値 ΔRE = RE(次の打席の状況) − RE(この打席の状況) + この打席で入った得点
      2. 結果ごとに ΔRE を平均 → 得点価値（線形加重）
      3. 凡退（三振・凡打・犠飛。失策出塁は除く）の得点価値を引く
      4. リーグの wOBA がリーグの出塁率と同じになるように全体を定数倍（wOBA スケール）
    Returns: dict(weights=係数 {BB,HBP,S,D,T,HR}, scale, league_obp, out_value, table=結果ごとの得点価値の表)
    """
    d = add_result_columns(df_runs)
    d['runner_idx'] = d['ランナー'].fillna('').map(RUNNER_MAP).fillna(0).astype(int)
    arr = re24.values
    d['RE'] = [arr[o, r] for o, r in zip(d['アウト'].astype(int), d['runner_idx'])]
    g = d.groupby(['game_id', 'イニング'], sort=False)
    d['dRE'] = g['RE'].shift(-1).fillna(0) - d['RE'] + (d['runs_after'] - g['runs_after'].shift(-1).fillna(0))
    d['ev'] = d['結果']
    d.loc[(d['結果'] == 'OUT') & d['本文'].fillna('').str.contains(ERROR_TEXT), 'ev'] = 'ROE'
    table = d.groupby('ev')['dRE'].agg(得点価値='mean', 件数='size')
    out_value = float(d[d['ev'].isin(['OUT', 'SO', 'SF'])]['dRE'].mean())

    c = d['結果'].value_counts()
    n = {k: int(c.get(k, 0)) for k in ('1B', '2B', '3B', 'HR', 'BB', 'IBB', 'HBP', 'SF', 'SAC')}
    hits = n['1B'] + n['2B'] + n['3B'] + n['HR']
    ab = int((~d['結果'].isin(['BB', 'IBB', 'HBP', 'SF', 'SAC', 'UNKNOWN'])).sum())
    obp = (hits + n['BB'] + n['IBB'] + n['HBP']) / (ab + n['BB'] + n['IBB'] + n['HBP'] + n['SF'])
    key = {'BB': 'BB', 'HBP': 'HBP', 'S': '1B', 'D': '2B', 'T': '3B', 'HR': 'HR'}
    raw = {k: float(table.loc[e, '得点価値']) - out_value for k, e in key.items()}
    raw_num = sum(raw[k] * n[e] for k, e in key.items())
    scale = obp / (raw_num / (ab + n['BB'] + n['HBP'] + n['SF']))
    table['凡退との差'] = table['得点価値'] - out_value
    return {'weights': {k: v * scale for k, v in raw.items()}, 'scale': float(scale),
            'league_obp': float(obp), 'out_value': out_value, 'table': table}


RISP_BITS = {'2塁', '3塁', '1,2塁', '1,3塁', '2,3塁', '満塁'}   # 得点圏


def build_pa_table(df_runs: pd.DataFrame, df_players: pd.DataFrame | None, model: dict) -> pd.DataFrame:
    """
    条件別 wOBA 用の打席の表（calc_runs_after の出力。オールスターを除き、ポストシーズンは含めてよい）。
    列: gid, 日付, 順（試合日の順）, 区分, 打者ID, 打者名, 投手ID, 投手名, 打者球団, 投手球団, ホーム/ビジター,
        イニング番号, アウト, 走者, 結果, 打者の打席, 投手の腕, 打者タイプ, 投手タイプ, woba_num, woba_den
    """
    d = attach_player_info(add_woba_columns(add_result_columns(df_runs)), df_players)
    d = d[d['結果'] != 'UNKNOWN']
    side = np.where(d['イニング'].astype(str).str.contains('表'), 'ビジター', 'ホーム')
    bat_raw = np.where(side == 'ビジター', d['away_team_raw'], d['home_team_raw'])
    teams = {t: normalize_team_name(t) for t in pd.unique(np.concatenate([d['away_team_raw'].dropna().unique(),
                                                                       d['home_team_raw'].dropna().unique()]))}
    names = {}
    if df_players is not None and not df_players.empty:
        names = dict(zip(df_players['選手ID'].apply(normalize_player_id), df_players['選手名']))
    gid = d['game_id'].astype(int)
    out = pd.DataFrame({
        'gid': gid,
        '日付': d['日付'] if '日付' in d.columns else None,
        '順': game_order(d),
        '区分': np.where(gid.isin(POSTSEASON_IDS), 'ポストシーズン', 'レギュラーシーズン'),
        '打者ID': d['打者ID'], '投手ID': d['投手ID'],
        '打者名': d['打者ID'].map(names).fillna(d['選手名']),
        '投手名': d['投手ID'].map(names).fillna(d['投手名'] if '投手名' in d else None),
        '打者球団': pd.Series(bat_raw, index=d.index).map(teams),
        '投手球団': d['対戦球団'],
        'ホーム/ビジター': side,
        'イニング番号': d['イニング'].map(lambda x: _inning_sort_key(x)[0]),
        'アウト': d['アウト'].astype(int),
        '走者': d['ランナー'].fillna('').replace('', '走者なし'),
        '結果': d['結果'],
        '打者の打席': d['打者_打席'], '投手の腕': d['投手_腕'],
        '打者タイプ': batter_type_label(d['打者_打席'], d['打者ID'].map(model['batters']['長打型'])),
        '投手タイプ': pitcher_type_label(d['投手_腕'], d['投手ID'].map(model['pitchers']['速球派'])),
        'woba_num': d['woba_num'], 'woba_den': d['woba_den'],
    })
    return out.reset_index(drop=True)


def woba_stats(pa: pd.DataFrame) -> dict:
    """打席の表（build_pa_table の行）から打撃成績と wOBA を計算する"""
    c = pa['結果'].value_counts()
    n = {k: int(c.get(k, 0)) for k in ('1B', '2B', '3B', 'HR', 'BB', 'IBB', 'HBP', 'SO', 'SF', 'SAC')}
    h = n['1B'] + n['2B'] + n['3B'] + n['HR']
    tpa = len(pa)
    ab = tpa - n['BB'] - n['IBB'] - n['HBP'] - n['SF'] - n['SAC']
    obp_den = ab + n['BB'] + n['IBB'] + n['HBP'] + n['SF']
    den = pa['woba_den'].sum()
    return {'打席': tpa, '打数': ab, '安打': h, '二塁打': n['2B'], '三塁打': n['3B'], '本塁打': n['HR'],
            '四球': n['BB'] + n['IBB'], '敬遠': n['IBB'], '死球': n['HBP'], '三振': n['SO'],
            '犠打': n['SAC'], '犠飛': n['SF'],
            '打率': h / ab if ab else np.nan,
            '出塁率': (h + n['BB'] + n['IBB'] + n['HBP']) / obp_den if obp_den else np.nan,
            '長打率': (n['1B'] + 2 * n['2B'] + 3 * n['3B'] + 4 * n['HR']) / ab if ab else np.nan,
            'wOBA': pa['woba_num'].sum() / den if den else np.nan}


def woba_breakdown(pa: pd.DataFrame, by: str) -> pd.DataFrame:
    """条件（列名 by）ごとの打撃成績と wOBA の表"""
    rows = []
    for key, g in pa.groupby(by, dropna=False):
        r = {by: key if pd.notna(key) else '不明'}
        r.update(woba_stats(g))
        rows.append(r)
    return pd.DataFrame(rows)



# ============================================================
# Step 11: メインの予測で使う条件別 wOBA（2026-11-26）
#   打者の wOBA を「いまの条件」（走者・アウト・対戦球団・ホーム/ビジター など）での成績に置き換える。
#   条件で絞ると打席が少なくなるので、打者の全体 wOBA（相性モデルの収縮後）へ C_COND 打席分収縮する。
#     条件別 wOBA = (条件での wOBA 分子 + C_COND × 全体 wOBA) / (条件での分母 + C_COND)
#   検証（validate.py）では、走者・得点圏・アウト・対戦球団の条件を入れても予測はほぼ変わらない
#   （C=200 で RE24 だけとの差の改善は ±0.0002 以内）。ホーム/ビジターはポストシーズンでわずかに改善。
# ============================================================
C_COND = 200
COND_COLUMNS = {'走者': '走者', '得点圏': '得点圏', 'アウト': 'アウト', '対戦球団': '投手球団',
                'ホーム/ビジター': 'ホーム/ビジター'}


def conditional_batter_woba(model: dict, batter_id, conds: dict, c: float = C_COND) -> dict:
    """
    conds: {'走者': '1,2塁', 'アウト': 1, '対戦球団': '巨人', 'ホーム/ビジター': 'ホーム', '得点圏': True} の一部
    レギュラーシーズンの打席だけを使う。Returns: w（収縮後）, 生の wOBA, 打席, 全体 wOBA
    """
    pa = model.get('pa')
    bid = normalize_player_id(batter_id)
    base = float(model['batters']['w'].get(bid, model['lg']))
    if pa is None or bid is None:
        return {'w': base, 'wOBA': np.nan, '打席': 0, '全体': base}
    d = pa[(pa['打者ID'] == bid) & (pa['区分'] == 'レギュラーシーズン')]
    for k, v in conds.items():
        if k == '得点圏':
            d = d[d['走者'].isin(RISP_BITS) == bool(v)]
        else:
            d = d[d[COND_COLUMNS[k]] == v]
    num, den = float(d['woba_num'].sum()), float(d['woba_den'].sum())
    return {'w': (num + c * base) / (den + c), 'wOBA': num / den if den else np.nan,
            '打席': int(den), '全体': base}


# ============================================================
# 予測の検証（アプリの「予測の検証」ページ。validate.py --export-app の表を集計する。2026-12-17）
# ============================================================
VALIDATION_TARGETS = {'ΔRE': '打席の得点価値（ΔRE）', '得点': 'イニング終了までの得点（runs_after）'}


def validation_methods(df: pd.DataFrame) -> list[str]:
    """表に入っている予測方法の名前（列「{方法}|ΔRE」から）"""
    return [c.split('|')[0] for c in df.columns if c.endswith('|ΔRE')]


def compare_methods(df: pd.DataFrame, methods: list[str], target: str = 'ΔRE', base: str = 'RE24のみ',
                    n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """
    予測方法ごとの誤差の比較。target は 'ΔRE'（打席の得点価値）か '得点'（イニング終了までの得点）。
      RMSE      = √(平均((実際 − 予測)²))。小さいほど良い
      基準との差 = RMSE − 基準（RE24のみ）の RMSE。マイナスなら基準より良い
      95%区間   = 試合単位のブートストラップ（テストの試合を重複ありで選び直して n_boot 回計算）
      改善の割合 = ブートストラップで基準より良かった割合
      平均誤差   = 平均(予測 − 実際)。プラスなら多めに予測している
      log loss  = −平均(log 実際の結果の確率)。結果の確率を出す方法だけ。小さいほど良い
    """
    rng = np.random.default_rng(seed)
    y = df[target].to_numpy(dtype=float)
    games = df['game_id'].astype(str).to_numpy()
    uniq, gidx = np.unique(games, return_inverse=True)
    boot = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    cnt = np.bincount(gidx, minlength=len(uniq)).astype(float)
    n_b = cnt[boot].sum(axis=1)

    def _rmse_boot(e2):
        s = np.bincount(gidx, weights=e2, minlength=len(uniq))
        return np.sqrt(s[boot].sum(axis=1) / n_b)

    base_e2 = (y - df[f'{base}|{target}'].to_numpy(dtype=float)) ** 2
    base_rmse, base_b = float(np.sqrt(base_e2.mean())), _rmse_boot(base_e2)
    rows = []
    for m in methods:
        pred = df[f'{m}|{target}'].to_numpy(dtype=float)
        e2 = (y - pred) ** 2
        rmse = float(np.sqrt(e2.mean()))
        d_b = _rmse_boot(e2) - base_b
        prob_col = f'{m}|確率'
        rows.append({'予測方法': m, 'RMSE': rmse, '基準との差': rmse - base_rmse,
                     '95%区間 下限': float(np.percentile(d_b, 2.5)), '95%区間 上限': float(np.percentile(d_b, 97.5)),
                     '基準より良い割合': float((d_b < 0).mean()) if m != base else np.nan,
                     '平均誤差': float((pred - y).mean()),
                     'log loss': (float(-np.log(np.clip(df[prob_col].to_numpy(dtype=float), 1e-12, 1)).mean())
                                  if prob_col in df.columns else np.nan)})
    return pd.DataFrame(rows).sort_values('RMSE').reset_index(drop=True)


def calibration_table(df: pd.DataFrame, method: str, target: str = 'ΔRE', n_bins: int = 10) -> pd.DataFrame:
    """予測値の小さい順に n_bins 等分し、区間ごとの予測の平均と実際の平均（予測が当たっていれば同じになる）"""
    d = pd.DataFrame({'予測': df[f'{method}|{target}'].astype(float), '実際': df[target].astype(float)}).dropna()
    d['区間'] = pd.qcut(d['予測'].rank(method='first'), n_bins, labels=False) + 1
    return d.groupby('区間').agg(予測の平均=('予測', 'mean'), 実際の平均=('実際', 'mean'), 打席=('実際', 'size')).reset_index()


def player_error_table(df: pd.DataFrame, methods: list[str], min_pa: int = 30) -> pd.DataFrame:
    """打者ごとに、テストの打席の実際の ΔRE の合計と、各方法の予測の合計（予測より打った/打てなかった選手が分かる）"""
    g = df.groupby(['打者ID', '打者'])
    out = g.agg(打席=('ΔRE', 'size'), 実際=('ΔRE', 'sum'))
    for m in methods:
        out[m] = g[f'{m}|ΔRE'].sum()
    return out[out['打席'] >= min_pa].reset_index().sort_values('打席', ascending=False)
