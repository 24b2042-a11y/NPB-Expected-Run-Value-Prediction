"""
past_data.py — 過去シーズン（2023〜2025年、NPB 公式のプレーバイプレー）を予測に使うための集計（2026-12-10）

  python past_data.py      # data/past/id_map.csv と data/past/season_stats.csv を作る（npb_scraper.py の後に実行）

id_map.csv       : NPB の選手ID（8桁）→ スポナビの選手ID（2026年の選手）。氏名・投打・球団で対応させる
season_stats.csv : 年 × 役割（打者/投手）× 選手 のレギュラーシーズンの打席結果の数
                   （wOBA の分子・分母、7種類の結果）。役割「リーグ」の行はその年のリーグ全体。選手の実力の推定に使う
past_runs.csv.gz : 過去シーズンのレギュラーシーズンの全打席（イニング残り得点 runs_after つき、2026-12-17）。
                   選手ID はスポナビの ID に置き換え、対応しない選手は 'N' + NPB の ID。
                   RE24・係数 k・相性・走者の進み方・機械学習の学習データに使う
アプリ・検証はこの2つの表だけを読む（試合ごとの CSV 約2,600個は読まない）

対応のさせ方（スポナビは登録名「レイエス」、NPB は「F.レイエス」「YG安田(安田 悠馬)」のような表記）
  1. NPB の表記から「頭文字.」と括弧を外した名前の候補を作り、空白・中黒を除いて比べる（髙→高 などの異体字もそろえる）
  2. 投打が両方わかるときは一致するものだけ
  3. 役割が合うものだけ（2026年に投手の選手は過去に投げている、野手は過去に打席がある）
  4. 候補が複数（オスナ2人など）のときは、2025年までに最後に出場した球団と 2026年の球団が同じものだけ
  5. それでも1対1に決まらない選手は対応させない（過去の成績を使わず、今季の成績だけで予測する）
"""
import glob
import os
import re
import sys
import unicodedata

import pandas as pd

import core
from ml import EVENTS, EVENT_OF_CODE

ROOT = os.path.dirname(os.path.abspath(__file__))
PAST_DIR = os.path.join(ROOT, 'data', 'past')
ID_MAP_CSV = os.path.join(PAST_DIR, 'id_map.csv')
SEASON_STATS_CSV = os.path.join(PAST_DIR, 'season_stats.csv')
PAST_RUNS_CSV = os.path.join(PAST_DIR, 'past_runs.csv.gz')
PAST_RUNS_COLS = ['game_id', '年', '日付', 'イニング', '打席順', 'アウト', 'ランナー', '選手名', '打者ID', '投手名', '投手ID',
                  '本文', 'runs_after', 'home_team_raw', 'away_team_raw']
PLAYERS_NPB_CSV = os.path.join(PAST_DIR, 'players_npb.csv')
PLAYERS_SPONAVI_CSV = os.path.join(ROOT, 'data', 'players.csv')

# 異体字（スポナビと NPB で表記が違うことがある）
_VARIANTS = str.maketrans({'髙': '高', '﨑': '崎', '嵜': '崎', '德': '徳', '濵': '浜', '濱': '浜', '邊': '辺', '邉': '辺',
                           '齋': '斎', '齊': '斉', '櫻': '桜', '眞': '真', '冨': '富', '條': '条', '槇': '槙', '藪': '薮'})


def name_key(s) -> str:
    """名前の比較用キー（全角/半角・空白・中黒・異体字の違いを無視）"""
    s = unicodedata.normalize('NFKC', str(s or '')).translate(_VARIANTS)
    return re.sub(r'[\s・･]', '', s)


def npb_name_keys(name) -> set[str]:
    """NPB の表記（'近本 光司' 'F.レイエス' 'YG安田(安田 悠馬)'）から、比較用キーの候補"""
    s = unicodedata.normalize('NFKC', str(name or '')).strip()
    cands = {s}
    m = re.match(r'^(.*?)\((.*)\)$', s)
    if m:
        cands |= {m.group(1), m.group(2)}
    cands |= {re.sub(r'^[A-Za-z]+\.\s*', '', c) for c in list(cands)}
    return {name_key(c) for c in cands if c}


# ============================================================
# 過去シーズンの打席
# ============================================================
def load_season(year: int, regular_only: bool = True) -> pd.DataFrame:
    """その年の打席（core.add_result_columns 済み）。列 年・日付・打者球団・投手球団 を付ける"""
    season_dir = os.path.join(PAST_DIR, str(year))
    games = pd.read_csv(os.path.join(season_dir, 'games.csv'), encoding='utf-8-sig', dtype=str).set_index('試合ID')
    if regular_only:
        games = games[games['区分'] == 'レギュラーシーズン']
    dfs = []
    for f in glob.glob(os.path.join(season_dir, 'gamedata', '*_details.csv')):
        gid = os.path.basename(f).split('_', 1)[0]
        if gid not in games.index:
            continue
        d = pd.read_csv(f, encoding='utf-8-sig', dtype={'打者ID': str, '投手ID': str})
        d['game_id'] = gid
        d['home_team_raw'] = games.at[gid, 'ホーム']
        d['away_team_raw'] = games.at[gid, 'ビジター']
        d['日付'] = games.at[gid, '日付']
        dfs.append(d)
    df = core.add_result_columns(core.calc_runs_after(core.concat_details(dfs)))
    df['年'] = year
    df['日付'] = df['game_id'].map(games['日付'])
    top = df['攻撃'].eq('away')
    df['打者球団'] = df['away_team_raw'].where(top, df['home_team_raw']).map(core.normalize_team_name)
    df['投手球団'] = df['home_team_raw'].where(top, df['away_team_raw']).map(core.normalize_team_name)
    return df


def past_years() -> list[int]:
    return sorted(int(d) for d in os.listdir(PAST_DIR) if d.isdigit()) if os.path.isdir(PAST_DIR) else []


# ============================================================
# 選手IDの対応
# ============================================================
def build_id_map(past: pd.DataFrame) -> pd.DataFrame:
    """NPB の選手ID → スポナビの選手ID。past は load_season を連結したもの（最後の所属球団に使う）"""
    pn = pd.read_csv(PLAYERS_NPB_CSV, encoding='utf-8-sig', dtype=str)
    sp = pd.read_csv(PLAYERS_SPONAVI_CSV, encoding='utf-8-sig', dtype={'選手ID': str})
    sp['選手ID'] = sp['選手ID'].map(core.normalize_player_id)
    sp['key'] = sp['選手名'].map(name_key)
    sp['球団短'] = sp['球団'].map(core.normalize_team_name)

    # 過去に最後に出場した球団（打者・投手のどちらでも）
    ev = pd.concat([past[['日付', '打者ID', '打者球団']].set_axis(['日付', 'id', '球団'], axis=1),
                    past[['日付', '投手ID', '投手球団']].set_axis(['日付', 'id', '球団'], axis=1)]).dropna()
    last_team = ev.sort_values('日付', kind='stable').groupby('id')['球団'].last()
    n_bf, n_pa = past['投手ID'].value_counts(), past['打者ID'].value_counts()
    pitched = set(n_bf.index)
    # 野手 = 打席が対戦打者数より多い選手（投手の打席（セ・リーグ）や、野手の登板は役割に数えない）
    batted = {i for i, n in n_pa.items() if n > n_bf.get(i, 0)}

    keys = {r.選手ID: npb_name_keys(r.選手名) for r in pn.itertuples(index=False)}
    toda = dict(zip(pn['選手ID'], pn['投打']))
    pairs = []
    for s in sp.itertuples(index=False):
        cand = [nid for nid, ks in keys.items() if s.key in ks
                and (not isinstance(s.投打, str) or not isinstance(toda.get(nid), str) or s.投打 == toda[nid])]
        # 役割が合うものだけ（例: 2026年の投手ウレーニャと、2024年に打席だけの E.ウレーニャは別人）
        if s.ポジション == '投手':
            cand = [nid for nid in cand if nid in pitched]
        elif isinstance(s.ポジション, str):
            cand = [nid for nid in cand if nid in batted]
        if len(cand) > 1:   # 同名・同じ投打 → 最後の所属球団で絞る
            cand = [nid for nid in cand if last_team.get(nid) == s.球団短]
        if len(cand) == 1:
            pairs.append((cand[0], s.選手ID))
    m = pd.DataFrame(pairs, columns=['NPB選手ID', 'スポナビID'])
    # 1対1にならない対応は使わない
    m = m[~m['NPB選手ID'].duplicated(keep=False) & ~m['スポナビID'].duplicated(keep=False)]
    m['NPB選手名'] = m['NPB選手ID'].map(dict(zip(pn['選手ID'], pn['選手名'])))
    m['スポナビ選手名'] = m['スポナビID'].map(dict(zip(sp['選手ID'], sp['選手名'])))
    return m.sort_values('NPB選手ID').reset_index(drop=True)


# ============================================================
# 年 × 選手 の集計
# ============================================================
def season_stats(past: pd.DataFrame, id_map: pd.DataFrame) -> pd.DataFrame:
    """年 × 役割 × 選手 の wOBA の分子・分母と7種類の結果の数。役割「リーグ」はその年の全体"""
    d = core.add_woba_columns(past)
    d['ev'] = d['結果'].map(EVENT_OF_CODE)
    to_sp = dict(zip(id_map['NPB選手ID'], id_map['スポナビID']))
    rows = []
    for role, col, name_col in (('打者', '打者ID', '選手名'), ('投手', '投手ID', '投手名')):
        x = d[d[col].notna()]
        g = x.groupby(['年', col])
        s = g.agg(woba_num=('woba_num', 'sum'), woba_den=('woba_den', 'sum'), 選手名=(name_col, 'last'))
        ev = x[x['ev'].notna()].groupby(['年', col])['ev'].value_counts().unstack(fill_value=0)
        s = s.join(ev.reindex(columns=EVENTS, fill_value=0), how='left').fillna({e: 0 for e in EVENTS})
        s = s.reset_index().rename(columns={col: 'NPB選手ID'})
        s.insert(1, '役割', role)
        rows.append(s)
    lg = d.groupby('年').agg(woba_num=('woba_num', 'sum'), woba_den=('woba_den', 'sum'))
    lev = d[d['ev'].notna()].groupby('年')['ev'].value_counts().unstack(fill_value=0).reindex(columns=EVENTS, fill_value=0)
    lg = lg.join(lev).reset_index()
    lg['役割'] = 'リーグ'
    lg['NPB選手ID'] = None
    out = pd.concat(rows + [lg], ignore_index=True)
    out['スポナビID'] = out['NPB選手ID'].map(to_sp)
    out[EVENTS] = out[EVENTS].astype(int)
    out['打席'] = out[EVENTS].sum(axis=1)
    cols = ['年', '役割', 'NPB選手ID', 'スポナビID', '選手名', '打席', 'woba_num', 'woba_den'] + EVENTS
    return out[cols].sort_values(['年', '役割', 'NPB選手ID']).reset_index(drop=True)


def past_runs_table(past: pd.DataFrame, id_map: pd.DataFrame) -> pd.DataFrame:
    """過去シーズンの全打席（学習データ用）。選手ID をスポナビの ID に置き換え、対応しない選手は 'N' + NPB の ID"""
    to_sp = dict(zip(id_map['NPB選手ID'], id_map['スポナビID']))
    d = past.copy()
    for c in ('打者ID', '投手ID'):
        d[c] = d[c].map(lambda v: to_sp.get(v, f'N{v}') if isinstance(v, str) and v else None)
    d['本文'] = d['本文'].str.replace(r'\s*先 \d+-\d+ 後$', '', regex=True)   # 得点の表記は runs_after に入れたので消す
    return d[PAST_RUNS_COLS].reset_index(drop=True)


def build(years: list[int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    years = years or past_years()
    past = pd.concat([load_season(y) for y in years], ignore_index=True)
    id_map = build_id_map(past)
    stats = season_stats(past, id_map)
    return id_map, stats, past_runs_table(past, id_map)


if __name__ == '__main__':
    years = [int(a) for a in sys.argv[1:]] or past_years()
    if not years:
        raise SystemExit('data/past に過去シーズンがありません。先に python npb_scraper.py --season 2025 などを実行してください')
    id_map, stats, runs = build(years)
    id_map.to_csv(ID_MAP_CSV, index=False, encoding='utf-8-sig', lineterminator='\n')
    stats.to_csv(SEASON_STATS_CSV, index=False, encoding='utf-8-sig', lineterminator='\n')
    runs.to_csv(PAST_RUNS_CSV, index=False, encoding='utf-8-sig', lineterminator='\n', compression='gzip')
    print(f'保存: {PAST_RUNS_CSV}（{len(runs):,} 打席）')
    sp_n = stats[stats['役割'] != 'リーグ']
    print(f'{years}: 選手の対応 {len(id_map)} 人 → {ID_MAP_CSV}')
    for role in ('打者', '投手'):
        r = sp_n[sp_n['役割'] == role]
        share = r.loc[r['スポナビID'].notna(), 'woba_den'].sum() / r['woba_den'].sum()
        print(f'  {role}: {r["NPB選手ID"].nunique()} 人、うち 2026年の選手と対応 {r.loc[r["スポナビID"].notna(), "NPB選手ID"].nunique()} 人'
              f'（過去の打席の {share:.0%}）')
    lg = stats[stats['役割'] == 'リーグ'].set_index('年')
    print('  リーグ平均 wOBA:', {int(y): round(float(v), 3) for y, v in (lg['woba_num'] / lg['woba_den']).items()})
    print(f'保存: {SEASON_STATS_CSV}（{len(stats)} 行）')
