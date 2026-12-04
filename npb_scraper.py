"""
npb_scraper.py — NPB 公式サイト（npb.jp）から過去シーズンの一球速報（プレーバイプレー）を取得する（2026-12-03）

スポナビは今シーズン（2026年）のページしか残っていないため、2023〜2025年は NPB 公式の試合速報を使う。
  試合の一覧 : https://npb.jp/games/{年}/schedule_{月}_detail.html（ポストシーズン・オールスターも載る）
  1試合     : https://npb.jp/scores/{年}/{月日}/{ホーム}-{ビジター}-{回戦}/playbyplay.html
              アウト・塁上・打者（選手ページへのリンク＝NPB の選手ID）・カウント・結果、先発・投手交代、イニングごとの得点
  選手      : https://npb.jp/bis/players/{選手ID}.html（氏名・投打・生年月日）

出力（スポナビ版 data/gamedata と同じ列。core.py の処理をそのまま使える）
  data/past/{年}/games.csv                 試合ID, 日付, ビジター, ホーム, 区分, ビジター得点, ホーム得点, URL
  data/past/{年}/gamedata/{試合ID}_{ホーム}vs.{ビジター}_details.csv
      イニング, 打席順, 打順（空）, 選手名, アウト, ランナー, 本文, 打者ID, 投手名, 投手ID, 攻撃, カウント
  data/past/players_npb.csv               選手ID, 選手名, 選手名_key, 球団, 投, 打, 投打, ポジション, 生年月日, スポナビID

スポナビ版との違い
  - 試合ID は {年}{連番5桁}（例: 202500001）。選手ID は NPB の8桁の ID（スポナビは7桁）。
    今の選手と結びつけるときは players_npb.csv の「スポナビID」（氏名で data/players.csv と対応させたもの）を使う
  - 本文に得点の表記がないので、各行の前後の「アウト・走者」の変化から入った得点を計算し、
    「先 3-2 後」の形で本文の後ろに付ける（core.calc_runs_after がこの表記から得点を読む）。
    半イニングの最後の打席の得点は、スコアボードのその回の得点から逆算する
  - 盗塁などの走者の行は、次の打席の本文の前に付ける（スポナビと同じ書き方）。攻撃が終わった行（盗塁死で3アウトなど）は1行で残す
  - 打順はない（代打は「代打・」を取った名前）

使い方（手元の PC で。サーバーへの負担を避けるため、間隔は 1.5 秒以上）
  python npb_scraper.py --season 2025                 # 2025年の全試合（約900試合・約25分）
  python npb_scraper.py --season 2025 --limit 5       # 試しに5試合
  python npb_scraper.py --players                     # 取得済みの全シーズンの選手ページ（投打・氏名）
  python npb_scraper.py --season 2025 --refetch       # 取得済みの試合も作り直す（ページは data/past/_html に保存してあるので、2回目からはネット不要）
途中で止めても、もう一度実行すると取得済みの試合は飛ばす。
"""
import os
import re
import sys
import time
import unicodedata

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE = 'https://npb.jp'
HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) '
                         'Chrome/124.0 Safari/537.36'}
ROOT = os.path.dirname(os.path.abspath(__file__))
PAST_DIR = os.path.join(ROOT, 'data', 'past')

# NPB 公式の日程表の球団名 → スポナビのカード名（core.normalize_team_name で同じ短縮名になる）
TEAM_FULL = {
    '巨人': '読売ジャイアンツ', 'ヤクルト': '東京ヤクルトスワローズ', 'DeNA': '横浜DeNAベイスターズ',
    '中日': '中日ドラゴンズ', '阪神': '阪神タイガース', '広島': '広島東洋カープ',
    'ソフトバンク': '福岡ソフトバンクホークス', '日本ハム': '北海道日本ハムファイターズ',
    'オリックス': 'オリックス・バファローズ', '楽天': '東北楽天ゴールデンイーグルス',
    '西武': '埼玉西武ライオンズ', 'ロッテ': '千葉ロッテマリーンズ',
    'セ・リーグ': 'オールセリーグ', 'パ・リーグ': 'オールパリーグ',
}
N_REGULAR = 143   # 1球団のレギュラーシーズンの試合数

RE_CARD = re.compile(r'^(\S+) (\d+) - (\d+) (\S+)$')
RE_INNING = re.compile(r'(\d+)回(表|裏)')
RE_PLAYER = re.compile(r'/bis/players/(\d+)\.html')
RE_RBI = re.compile(r'打点(\d+)')
RUNNERS = {'': '', '1塁': '1塁', '2塁': '2塁', '3塁': '3塁', '1・2塁': '1,2塁', '1・3塁': '1,3塁',
           '2・3塁': '2,3塁', '満塁': '満塁'}
N_RUNNERS = {'': 0, '1塁': 1, '2塁': 1, '3塁': 1, '1,2塁': 2, '1,3塁': 2, '2,3塁': 2, '満塁': 3}
RE_UNSAFE = re.compile(r'[\\/:*?"<>| ]')


def _get(path: str, sleep_sec: float) -> requests.Response:
    resp = requests.get(BASE + path, headers=HEADERS, timeout=20)
    time.sleep(sleep_sec)
    resp.encoding = 'utf-8'
    return resp


def _text(tag) -> str:
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', tag.get_text(' ', strip=True))).strip()


# ============================================================
# 試合の一覧
# ============================================================
def parse_schedule(html: str, year: int) -> list[dict]:
    """月別の日程ページから、行われた試合（スコアのある試合）を取り出す"""
    soup = BeautifulSoup(html, 'html.parser')
    rows, date = [], None
    for tr in soup.select('table tr'):
        cells = tr.find_all(['th', 'td'], recursive=False)
        if not cells:
            continue
        i = 0
        if cells[0].name == 'th':
            m = re.match(r'^(\d{1,2})/(\d{1,2})', cells[0].get_text(strip=True))
            if not m:
                continue
            date, i = f'{year}-{int(m.group(1)):02d}-{int(m.group(2)):02d}', 1
        if date is None or len(cells) <= i:
            continue
        card = re.sub(r'\s+', ' ', cells[i].get_text(' ', strip=True)).strip()
        m = RE_CARD.match(card)
        link = tr.find('a', href=re.compile(r'/scores/'))
        if not m or not link:
            continue   # 中止・ノーゲーム・未開催
        home, hs, as_, away = m.groups()
        rows.append({'日付': date, 'ホーム短': home, 'ビジター短': away, 'ホーム得点': int(hs),
                     'ビジター得点': int(as_), 'URL': link['href']})
    return rows


def list_games(year: int, sleep_sec: float = 1.5) -> pd.DataFrame:
    """その年の試合の一覧（試合ID・区分つき）"""
    rows = []
    for month in range(3, 12):
        resp = _get(f'/games/{year}/schedule_{month:02d}_detail.html', sleep_sec)
        if resp.status_code == 200:
            rows += parse_schedule(resp.text, year)
    g = pd.DataFrame(rows).drop_duplicates('URL').sort_values(['日付', 'URL']).reset_index(drop=True)
    g.insert(0, '試合ID', [str(year * 100000 + i + 1) for i in range(len(g))])
    g['ホーム'] = g['ホーム短'].map(TEAM_FULL).fillna(g['ホーム短'])
    g['ビジター'] = g['ビジター短'].map(TEAM_FULL).fillna(g['ビジター短'])
    # 区分: オールスター / レギュラーシーズン（各球団 143 試合まで）/ ポストシーズン
    count, kubun = {}, []
    for h, a in zip(g['ホーム短'], g['ビジター短']):
        if 'リーグ' in h:
            kubun.append('オールスター')
        elif count.get(h, 0) < N_REGULAR and count.get(a, 0) < N_REGULAR:
            count[h] = count.get(h, 0) + 1
            count[a] = count.get(a, 0) + 1
            kubun.append('レギュラーシーズン')
        else:
            kubun.append('ポストシーズン')
    g['区分'] = kubun
    return g[['試合ID', '日付', 'ビジター', 'ホーム', '区分', 'ビジター得点', 'ホーム得点', 'URL']]


# ============================================================
# 1試合のプレーバイプレー
# ============================================================
def _line_score(soup) -> dict:
    """スコアボードの各回の得点 {'away': [..], 'home': [..]}（'X' や空は 0）"""
    out = {'away': [], 'home': []}
    table = soup.find('table', id='tablefix_ls')
    if table is None:
        return out
    for side, cls in (('away', 'top'), ('home', 'bottom')):
        tr = table.find('tr', class_=cls)
        if tr is None:
            continue
        for td in tr.find_all('td'):
            if 'total-1' in (td.get('class') or []):
                break
            m = re.match(r'\d+', td.get_text(strip=True))   # サヨナラの回は '1x'、攻撃なしは 'X'
            out[side].append(int(m.group()) if m else 0)
    return out


def _player(tag) -> tuple[str, str | None]:
    """リンクの (名前, 選手ID)"""
    m = RE_PLAYER.search(tag.get('href', '')) if tag is not None else None
    return (tag.get_text(strip=True) if tag is not None else ''), (m.group(1) if m else None)


def parse_playbyplay(html: str) -> tuple[pd.DataFrame, list[str]]:
    """
    playbyplay.html を、スポナビ版 _details.csv と同じ列の DataFrame にする。
    Returns: (df, 問題点のリスト)。問題点は得点の計算が合わないときなど
    """
    soup = BeautifulSoup(html, 'html.parser')
    prog = soup.find(id='progress')
    if prog is None:
        return pd.DataFrame(), ['プレーバイプレーがない']
    ls = _line_score(soup)
    halves, cur = [], None
    pitcher = {'away': None, 'home': None}   # 守備側の現在の投手 (名前, ID)
    for el in prog.find_all(['h5', 'tr']):
        if el.name == 'h5':
            m = RE_INNING.search(el.get_text())
            if m:
                cur = {'inning': int(m.group(1)), 'half': m.group(2), 'rows': []}
                halves.append(cur)
            continue
        tds = el.find_all('td')
        if cur is None or not tds:
            continue
        attack = 'away' if cur['half'] == '表' else 'home'
        defense = 'home' if attack == 'away' else 'away'
        if len(tds) == 1:   # 先発投手・投手交代・その他の交代
            t = tds[0].get_text(' ', strip=True)
            links = tds[0].find_all('a', href=RE_PLAYER)
            if ('先発投手' in t or '投手交代' in t) and links:
                pitcher[defense] = _player(links[-1])
            continue
        if len(tds) < 5:
            continue
        outs = int(re.sub(r'\D', '', tds[0].get_text()) or 0)
        runners = RUNNERS.get(tds[1].get_text(strip=True).replace('\xa0', ''), '')
        link = tds[2].find('a', href=RE_PLAYER)
        name, pid = _player(link) if link is not None else ('', None)
        text = _text(tds[4])
        rows_ = cur['rows']
        # 打席の結果と同時に起きた走者のプレー（三振と盗塁死の併殺など）や、打席の途中の交代（途中交代）は、
        # 完了した打席の行の後に「打席の前の状況」で書かれる。直前の打席の行と状況が同じ未完了の行は、その打席にまとめる
        # （走者のプレーは本文に付け、途中交代の行は捨てる）
        unfinished = link is None or re.search(r'途中交代|途中終了', text)
        if (unfinished and rows_ and rows_[-1]['pa']
                and (rows_[-1]['outs'], rows_[-1]['runners']) == (outs, runners)):
            if link is None:
                rows_[-1]['text'] += ' ' + text
            continue
        # 途中交代（代打が出てカウントを引き継ぐ）・途中終了（走者アウトで攻撃終了）は打席が完了していない
        pa = link is not None and not re.search(r'途中交代|途中終了', text)
        rows_.append({
            'outs': outs, 'runners': runners, 'pa': pa, '選手名': name, '打者ID': pid,
            'カウント': tds[3].get_text(strip=True).replace('\xa0', '').replace('より', ''),
            'text': text, 'pitcher': pitcher[defense], 'attack': attack,
        })

    problems, out = [], []
    score = {'away': 0, 'home': 0}
    for h in halves:
        rows = h['rows']
        if not rows:
            continue
        side = rows[0]['attack']
        idx = h['inning'] - 1
        total = ls[side][idx] if idx < len(ls[side]) else None
        # 走者の行（盗塁など）の状況が記録の誤りで前後の行と合わない（得点がマイナスになる）ときは、
        # その行の状況は使わず、本文だけ次の行の前に付ける（例: 2025/05/23 中日-阪神 6回裏、敬遠の後の盗塁の行が「走者なし」）
        k = 1
        while k < len(rows) - 1:
            a, b = rows[k], rows[k + 1]
            if (not a['選手名']
                    and N_RUNNERS[a['runners']] - N_RUNNERS[b['runners']] - (b['outs'] - a['outs']) < 0):
                b['text'] = a['text'] + ' ' + b['text']
                del rows[k]
                continue
            k += 1
        # 各行で入った得点 = (塁上の走者 + 打者) − (次の行の走者) − (増えたアウト)
        runs = []
        for k in range(len(rows) - 1):
            a, b = rows[k], rows[k + 1]
            r = N_RUNNERS[a['runners']] + int(a['pa']) - N_RUNNERS[b['runners']] - (b['outs'] - a['outs'])
            if r < 0:
                problems.append(f"{h['inning']}回{h['half']} 得点がマイナス（{a['text']}）")
                r = 0
            runs.append(r)
        last = (total - sum(runs)) if total is not None else 0
        if last < 0:
            problems.append(f"{h['inning']}回{h['half']} スコアボードと合わない")
            last = 0
        runs.append(last)

        seq, prefix = 0, ''
        for k, (row, r) in enumerate(zip(rows, runs)):
            score[side] += r
            note = f" 先 {score['away']}-{score['home']} 後"
            if not row['選手名'] and k < len(rows) - 1:   # 走者の行は次の打席の本文の前に付ける
                prefix += row['text'] + ' '
                continue
            seq += 1
            p = row['pitcher'] or (None, None)
            out.append({'イニング': f"{h['inning']}回{h['half']}", '打席順': seq, '打順': None,
                        '選手名': row['選手名'], 'アウト': row['outs'], 'ランナー': row['runners'],
                        '本文': prefix + row['text'] + note, '打者ID': row['打者ID'],
                        '投手名': p[0], '投手ID': p[1], '攻撃': side, 'カウント': row['カウント']})
            prefix = ''
    for side in ('away', 'home'):
        if score[side] != sum(ls[side]):
            problems.append(f'{side} の得点 {score[side]} がスコアボード {sum(ls[side])} と合わない')
    return pd.DataFrame(out), problems


# ============================================================
# 選手ページ
# ============================================================
def parse_player(html: str) -> dict:
    """選手ページから氏名・球団・投打・ポジション・生年月日"""
    soup = BeautifulSoup(html, 'html.parser')
    name = soup.find('li', id='pc_v_name')
    team = soup.find('li', id='pc_v_team')
    info = {}
    for tr in soup.find_all('tr'):
        th, td = tr.find('th'), tr.find('td')
        if th is not None and td is not None:
            info[th.get_text(strip=True)] = td.get_text(strip=True)
    toda = info.get('投打', '')
    m = re.match(r'(右|左)投(右|左|両)打', toda)
    return {'選手名': re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', name.get_text(strip=True))) if name else '',
            '球団': team.get_text(strip=True) if team else '', '投打': toda,
            '投': m.group(1) if m else None, '打': m.group(2) if m else None,
            'ポジション': info.get('ポジション'), '生年月日': info.get('生年月日')}


# ============================================================
# 実行
# ============================================================
def fetch_season(year: int, sleep_sec: float = 1.5, limit: int | None = None, refetch: bool = False) -> None:
    """
    その年の全試合を取得する。取得したページは data/past/_html/{年}/ に圧縮して保存し（git には入れない）、
    2回目以降はネットに接続せずそこから読み直す。refetch=True で取得済みの CSV も作り直す
    """
    import gzip
    season_dir = os.path.join(PAST_DIR, str(year))
    game_dir = os.path.join(season_dir, 'gamedata')
    html_dir = os.path.join(PAST_DIR, '_html', str(year))
    os.makedirs(game_dir, exist_ok=True)
    os.makedirs(html_dir, exist_ok=True)
    games_path = os.path.join(season_dir, 'games.csv')
    if os.path.exists(games_path):
        games = pd.read_csv(games_path, encoding='utf-8-sig', dtype=str)
    else:
        print(f'{year}年の日程を取得中...')
        games = list_games(year, sleep_sec)
        games.to_csv(games_path, index=False, encoding='utf-8-sig', lineterminator='\n')
    print(f'{year}年: {len(games)} 試合（{games["区分"].value_counts().to_dict()}）')
    have = set() if refetch else {f.split('_', 1)[0] for f in os.listdir(game_dir)}
    todo = games[~games['試合ID'].isin(have)]
    if limit:
        todo = todo.head(limit)
    n_ng, n_warn = 0, 0
    for i, g in enumerate(todo.itertuples(index=False), 1):
        cache = os.path.join(html_dir, f'{g.試合ID}.html.gz')
        if os.path.exists(cache):
            with gzip.open(cache, 'rt', encoding='utf-8') as fh:
                html = fh.read()
        else:
            try:
                resp = _get(g.URL + 'playbyplay.html', sleep_sec)
            except requests.RequestException as e:
                print(f'[{i}/{len(todo)}] {g.試合ID} 通信エラー {e}')
                n_ng += 1
                continue
            if resp.status_code != 200:
                print(f'[{i}/{len(todo)}] {g.試合ID} HTTP {resp.status_code}')
                n_ng += 1
                continue
            html = resp.text
            with gzip.open(cache, 'wt', encoding='utf-8') as fh:
                fh.write(html)
        for old in [f for f in os.listdir(game_dir) if f.startswith(g.試合ID + '_')]:
            os.remove(os.path.join(game_dir, old))
        df, problems = parse_playbyplay(html)
        if df.empty:
            print(f'[{i}/{len(todo)}] {g.試合ID} プレーバイプレーなし')
            n_ng += 1
            continue
        card = RE_UNSAFE.sub('_', f'{g.ホーム}vs.{g.ビジター}')
        df.to_csv(os.path.join(game_dir, f'{g.試合ID}_{card}_details.csv'), index=False, encoding='utf-8-sig',
                  lineterminator='\n')
        msg = f'[{i}/{len(todo)}] {g.試合ID} {g.日付} {g.ホーム}-{g.ビジター} {len(df)}打席'
        # 最後の行の得点表記が試合のスコアと一致するか
        m = re.search(r'先 (\d+)-(\d+) 後', df['本文'].iloc[-1])
        if not m or (m.group(1), m.group(2)) != (str(g.ビジター得点), str(g.ホーム得点)):
            problems.append('試合のスコアと合わない')
        if problems:
            n_warn += 1
            print(msg + f'  ⚠ {"; ".join(problems)}')
        elif i % 50 == 0:
            print(msg)
    print(f'完了: {len(todo) - n_ng} 試合 / 失敗 {n_ng} / 得点が合わない {n_warn}')


def fetch_players(sleep_sec: float = 1.5) -> None:
    """取得済みの全シーズンに出てくる選手のページを取得し、data/past/players_npb.csv に保存する"""
    import glob
    ids = set()
    for f in glob.glob(os.path.join(PAST_DIR, '*', 'gamedata', '*_details.csv')):
        d = pd.read_csv(f, encoding='utf-8-sig', dtype={'打者ID': str, '投手ID': str})
        ids |= set(d['打者ID'].dropna()) | set(d['投手ID'].dropna())
    path = os.path.join(PAST_DIR, 'players_npb.csv')
    old = pd.read_csv(path, encoding='utf-8-sig', dtype=str) if os.path.exists(path) else pd.DataFrame(columns=['選手ID'])
    todo = sorted(ids - set(old['選手ID']))
    print(f'選手 {len(ids)} 人のうち、未取得 {len(todo)} 人を取得します')
    rows, failed = [], []
    for i, pid in enumerate(todo, 1):
        try:
            resp = _get(f'/bis/players/{pid}.html', sleep_sec)
            if resp.status_code == 200:
                rows.append({'選手ID': pid, **parse_player(resp.text)})
            else:
                failed.append(f'{pid}(HTTP {resp.status_code})')
        except requests.RequestException as e:
            failed.append(f'{pid}({type(e).__name__})')
        if i % 50 == 0:
            print(f'  {i}/{len(todo)}')
    if failed:
        print(f'取得できなかった選手 {len(failed)} 人（もう一度実行すると取り直す）: {", ".join(failed[:10])}')
    new = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    new['選手名_key'] = new['選手名'].map(_name_key)
    # スポナビの選手ID（data/players.csv。2026年の選手）と氏名で対応させる。同名が複数いれば対応させない
    sp_path = os.path.join(ROOT, 'data', 'players.csv')
    if os.path.exists(sp_path):
        sp = pd.read_csv(sp_path, encoding='utf-8-sig', dtype={'選手ID': str})
        sp['key'] = sp['選手名'].map(_name_key)
        uniq = sp.drop_duplicates('key', keep=False).set_index('key')['選手ID']
        new['スポナビID'] = new['選手名_key'].map(uniq)
    cols = ['選手ID', '選手名', '選手名_key', '球団', '投', '打', '投打', 'ポジション', '生年月日', 'スポナビID']
    new[[c for c in cols if c in new.columns]].to_csv(path, index=False, encoding='utf-8-sig', lineterminator='\n')
    print(f'保存: {path}（{len(new)} 人、スポナビID と対応 {int(new.get("スポナビID", pd.Series()).notna().sum())} 人）')


def _name_key(s) -> str:
    s = unicodedata.normalize('NFKC', str(s or ''))
    return re.sub(r'[\s・]', '', s)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='NPB 公式サイトから過去シーズンのプレーバイプレーを取得する')
    ap.add_argument('--season', type=int, nargs='*', default=[], help='取得する年（例: 2023 2024 2025）')
    ap.add_argument('--players', action='store_true', help='取得済みの試合に出てくる選手のページ（投打・氏名）を取得')
    ap.add_argument('--refetch', action='store_true', help='取得済みの試合も作り直す（保存済みのページがあればネットに接続しない）')
    ap.add_argument('--limit', type=int, default=None, help='試しに取得する試合数')
    ap.add_argument('--sleep', type=float, default=1.5, help='リクエスト間隔（秒）。1.5 秒以上にする')
    args = ap.parse_args()
    if not args.season and not args.players:
        ap.print_help()
        sys.exit(0)
    for y in args.season:
        fetch_season(y, max(args.sleep, 1.0), args.limit, args.refetch)
    if args.players:
        fetch_players(max(args.sleep, 1.0))
