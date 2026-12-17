"""
app.py — NPB 得点期待値予測アプリ

構成:
  1. メインページ … 得点期待値予測 + 選手個人成績
  2. 試合シミュレーション / 条件別 wOBA
  3. 選手成績ページ … 打者・投手の成績を選んで閲覧
  データの取得・更新は手元のスクリプト（scraper.py など。README 参照）で行う
"""
import streamlit as st
import pandas as pd
import numpy as np
import os
import glob
import plotly.graph_objects as go
import plotly.express as px
import importlib

# Streamlit Cloud は、GitHub に push された新しい app.py を実行しても、前回読み込んだ
# 古い core.py などをメモリ（sys.modules）に残したままにすることがある。その状態で
# 新しく追加した名前を import すると ImportError になるため、自作モジュールは毎回
# 読み込み直す。依存する順（core → ml → game_sim → github_sync）に
# 1つずつ「読み込み直してから次を import する」こと。まとめて import してから reload すると、
# game_sim の import 時点ではまだ古い core が残っていて ImportError になる（2026-11-26）。
import sys
_LOCAL_MODULES = []
for _name in ('core', 'ml', 'game_sim', 'github_sync'):
    _LOCAL_MODULES.append(importlib.reload(sys.modules[_name]) if _name in sys.modules
                          else importlib.import_module(_name))

# st.cache_data のキャッシュは「キャッシュする関数のコード」と引数で判定されるため、
# core.py だけを直すと古い core.py で作った結果（列の足りない df_woba など）が使われ続ける。
# core.py などの中身のハッシュを引数として渡し、自作モジュールが変わったらキャッシュを作り直す。
import hashlib
import re
import unicodedata
CODE_VERSION = hashlib.md5(b''.join(
    open(_m.__file__, 'rb').read() for _m in _LOCAL_MODULES
)).hexdigest()[:12]

from core import (
    build_model_from_dfs, predict_type_one, find_batter_id, team_pitcher_weights,
    get_player_career, get_player_current_team, get_team_avg_runs_allowed,
    normalize_name, normalize_team_name, normalize_player_id, build_season_batting, batter_years, pitcher_years,
    RUNNER_LABEL, RUNNER_MAP, FORM_LEVELS, FORM_RATE, form_of,
    woba_stats, woba_breakdown, RISP_BITS as core_RISP, PAST_DECAY, load_past_runs,
    VALIDATION_TARGETS, validation_methods, compare_methods, calibration_table, player_error_table,
)
import game_sim
import ml
# build_model_from_dfs の戻り値に df_team_batting_stats（対戦球団ごとの
# 打率・得点期待値）と df_situational_stats（状況別の打率・得点期待値）が
# 追加されたのに合わせて main() 側の unpack と page_main() の引数を拡張。
#
# 実測データ（df_team_batting_stats）を選手名で突き合わせる際は、必ず
# core.normalize_name() で正規化してから比較する。単純な文字列一致だと、
# 表記ゆれ（全角/半角、空白、中黒など）で「対戦データ（nf3）はあるのに
# 実測データが表示されない」という不具合が起きるため。
from github_sync import (
    load_csv_from_github,
    load_details_from_github,
    load_batter_csv_from_github,
    load_pitcher_csv_from_github,
    load_players_csv_from_github,
    load_games_csv_from_github,
)

st.set_page_config(
    page_title='NPB 得点期待値予測',
    page_icon='⚾',
    layout='wide',
    initial_sidebar_state='expanded',
)

# 見切れ対策（2026-12-03）
#  - 指標（st.metric）のラベルは折り返して全文を出す
#  - 文字の指標（タイプ・クラスター名など）は text_metric で小さめの文字にして折り返す
st.markdown("""
<style>
[data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] div {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
}
[class*="st-key-textmetric"] [data-testid="stMetricValue"] {
    font-size: 1.35rem !important; line-height: 1.45 !important;
}
[class*="st-key-textmetric"] [data-testid="stMetricValue"] div,
[class*="st-key-textmetric"] [data-testid="stMetricValue"] p {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
    overflow-wrap: anywhere; word-break: normal;
}
[data-testid="stMetricLabel"] { height: auto !important; min-height: 1.5rem; }
[data-testid="stMetric"] { overflow: visible; }
</style>
""", unsafe_allow_html=True)


def text_metric(col, label: str, value: str, key: str, help: str | None = None) -> None:
    """文字の値の指標（数字用の大きな文字だと見切れるため、小さめの文字で折り返して表示する）"""
    with col.container(key=f'textmetric_{key}'):
        st.metric(label, value, help=help)


def name_matches(query: str, name) -> bool:
    """選手名の検索。空白（半角・全角）の有無と全角/半角の違いを無視する（「佐藤 輝明」でも「佐藤輝明」でも一致）"""
    def norm(x) -> str:
        return re.sub(r'\s', '', unicodedata.normalize('NFKC', str(x)))
    return norm(query) in norm(name)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
BATTER_CSV = os.path.join(BASE_DIR, 'data', 'all_batters_situational.csv')
PITCHER_CSV = os.path.join(BASE_DIR, 'data', 'all_pitchers.csv')
PLAYERS_CSV = os.path.join(BASE_DIR, 'data', 'players.csv')
GAMES_CSV   = os.path.join(BASE_DIR, 'data', 'games.csv')   # 試合ID → 試合日
PAST_STATS_PATH = 'data/past/season_stats.csv'   # 過去シーズンの集計（past_data.py で作る）
PAST_STATS_CSV  = os.path.join(BASE_DIR, *PAST_STATS_PATH.split('/'))
PAST_RUNS_CSV   = os.path.join(BASE_DIR, 'data', 'past', 'past_runs.csv.gz')   # 過去シーズンの全打席
GAMEDATA_DIR = os.path.join(BASE_DIR, 'data', 'gamedata')
STATS_DIR = os.path.join(BASE_DIR, 'data', '2023~2025打撃データ')
CURRENT_SEASON = 2026   # 「今シーズン」として表示する年（nf3 の y=0 = 当年度のデータ）

RUNNER_STR_MAP = {
    (False, False, False): '走者なし',
    (True,  False, False): '1塁',
    (False, True,  False): '2塁',
    (False, False, True):  '3塁',
    (True,  True,  False): '1,2塁',
    (True,  False, True):  '1,3塁',
    (False, True,  True):  '2,3塁',
    (True,  True,  True):  '満塁',
}


# ============================================================
# キャッシュ
# ============================================================
def load_details_local(data_dir: str = GAMEDATA_DIR) -> list[pd.DataFrame]:
    """
    data/gamedata/*_details.csv をローカルから読み込む（load_details_from_github のローカル版）。
    GitHub トークン未設定時に使う。
    """
    dfs = []
    for path in sorted(glob.glob(os.path.join(data_dir, '*_details.csv'))):
        fname = os.path.basename(path)
        try:
            df = pd.read_csv(path, encoding='utf-8-sig')
        except Exception:
            continue
        df['game_id'] = fname.split('_', 1)[0]
        card = fname.split('_', 1)[1].replace('_details.csv', '')
        home_raw, away_raw = card.split('vs.', 1) if 'vs.' in card else (None, None)
        df['home_team_raw'] = home_raw
        df['away_team_raw'] = away_raw
        dfs.append(df)
    return dfs


@st.cache_data(show_spinner='データを読み込んでいます...')
def load_model(token: str | None, repo_name: str | None, branch: str | None, code_version: str = CODE_VERSION):
    # token が無い（None）ときは GitHub を使わず、リポジトリ同梱のローカル data/ を読む
    if token:
        dfs, _ = load_details_from_github(token, repo_name, branch)
        batter_df = load_batter_csv_from_github(token, repo_name, branch)
        df_players = load_players_csv_from_github(token, repo_name, branch)
        df_games = load_games_csv_from_github(token, repo_name, branch)
    else:
        dfs = load_details_local()
        batter_df = None
        df_players = None
        df_games = None
    # 試合日（振替試合を日付の順に並べるのに使う）
    if df_games is None and os.path.exists(GAMES_CSV):
        df_games = pd.read_csv(GAMES_CSV, encoding='utf-8-sig', dtype={'試合ID': str, '日付': str})
    # 選手マスタ（投打・球速）。打者・投手のタイプ分けに使う
    if df_players is None and os.path.exists(PLAYERS_CSV):
        df_players = pd.read_csv(PLAYERS_CSV, encoding='utf-8-sig', dtype={'選手ID': str, '背番号': str})

    # 対戦成績CSVはまずGitHub上の最新版を試し、なければリポジトリ同梱のローカル版を使う
    if batter_df is None:
        batter_df = pd.read_csv(BATTER_CSV, encoding='utf-8-sig')

    # 過去シーズン（2023〜2025年）の集計。選手の実力の推定に過去の打席も使う（2026-12-10）
    past_dtype = {'NPB選手ID': str, 'スポナビID': str}
    past_stats = (load_csv_from_github(token, repo_name, PAST_STATS_PATH, branch, dtype=past_dtype) if token else None)
    if past_stats is None and os.path.exists(PAST_STATS_CSV):
        past_stats = pd.read_csv(PAST_STATS_CSV, encoding='utf-8-sig', dtype=past_dtype)

    # 過去シーズンの全打席（RE24・相性・走者の進み方・機械学習の学習データに使う。リポジトリ同梱。2026-12-17）
    past_runs = load_past_runs(PAST_RUNS_CSV)
    return build_model_from_dfs(dfs, batter_df, STATS_DIR, df_players, df_games, past_stats, past_runs)


@st.cache_resource(show_spinner='機械学習のモデルを学習しています（初回のみ 1〜2 分ほど。2023〜2026年の約26万打席）...')
def load_ml_model(_type_model: dict, n_pa: int, code_version: str = CODE_VERSION):
    """打席結果を予測する機械学習のモデル（ml.py）。n_pa・code_version が変わったら作り直す"""
    if _type_model is None or 'runs' not in _type_model:
        return None
    return ml.build_ml_model(_type_model['runs'], _type_model.get('players'), _type_model['re24'],
                             past=_type_model.get('past'), past_decay=_type_model.get('past_decay', PAST_DECAY),
                             past_runs=_type_model.get('past_runs'))


def _ml_hands(type_model: dict) -> dict:
    h = type_model['sim']['hands']
    return {'bats': h['打'].dropna().to_dict(), 'arm': h['投'].dropna().to_dict()}


def _ml_predict_24(mlm: dict, type_model: dict, batter_id, weights: dict, hv: str | None,
                   batter_form: str, pitcher_form: str) -> pd.DataFrame:
    """機械学習の 24 場面の予測。ホーム/ビジターが決まっていなければ両方の平均"""
    hands = _ml_hands(type_model)
    homes = [hv == 'ホーム'] if hv else [True, False]
    tabs = [ml.predict_24(mlm, batter_id, weights, h, hands, batter_form, pitcher_form) for h in homes]
    out = tabs[0].copy()
    num = out.columns[2:]
    out[num] = sum(t[num] for t in tabs) / len(tabs)
    return out


@st.cache_data(show_spinner='投手データを読み込んでいます...')
def load_pitchers(token: str | None, repo_name: str | None, branch: str | None, code_version: str = CODE_VERSION):
    """投手成績CSV（data/all_pitchers.csv）。まだ無い場合は None"""
    df = load_pitcher_csv_from_github(token, repo_name, branch) if token else None
    if df is None and os.path.exists(PITCHER_CSV):
        df = pd.read_csv(PITCHER_CSV, encoding='utf-8-sig')
    return df


@st.cache_data(show_spinner='今シーズンの成績を集計しています...')
def load_season_batting(token: str | None, repo_name: str | None, branch: str | None, code_version: str = CODE_VERSION):
    """対戦相手別の打者成績CSVを選手×球団ごとに合計した、今シーズンの通算成績"""
    batter_df = load_batter_csv_from_github(token, repo_name, branch) if token else None
    if batter_df is None:
        batter_df = pd.read_csv(BATTER_CSV, encoding='utf-8-sig')
    return build_season_batting(batter_df)


def get_github_cfg() -> dict | None:
    try:
        cfg = st.secrets['github']
        token = str(cfg['token']).strip()
        # 未入力やプレースホルダーのままだと HTTP ヘッダーに載せられず
        # UnicodeEncodeError になるため、未設定として扱う
        if not token or not token.isascii():
            return None
        return {
            'token':     token,
            'repo_name': cfg['repo_name'],
            'branch':    cfg.get('branch', 'main'),
        }
    except Exception:
        return None


# ============================================================
# 可視化
# ============================================================
def plot_re24_heatmap(re24, highlight_out=None, highlight_runner=None):
    z    = re24.values.astype(float)
    text = np.where(np.isnan(z), 'N/A', np.round(z, 2).astype(str))
    shapes = []
    if highlight_out is not None and highlight_runner is not None:
        r_idx = RUNNER_MAP.get(highlight_runner, 0)
        shapes.append(dict(
            type='rect',
            x0=r_idx - 0.5, x1=r_idx + 0.5,
            y0=highlight_out - 0.5, y1=highlight_out + 0.5,
            line=dict(color='crimson', width=3),
        ))
    fig = go.Figure(go.Heatmap(
        z=z, x=RUNNER_LABEL,
        y=['0アウト', '1アウト', '2アウト'],
        text=text, texttemplate='%{text}',
        colorscale='RdYlGn', showscale=True,
        colorbar=dict(title='期待得点'),
        zmin=0, zmax=float(np.nanmax(z)) if not np.all(np.isnan(z)) else 1,
    ))
    fig.update_layout(
        title='RE24 得点期待値行列', xaxis_title='ランナー状態',
        yaxis_title='アウトカウント', shapes=shapes,
        height=300, margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


def plot_24_bar(df_all, batter_name, opponent):
    df   = df_all.copy()
    df['場面'] = df['アウト'].astype(str) + 'out / ' + df['ランナー']
    df_p = df[df['期待得点'].notna()]
    fig  = px.bar(
        df_p, x='場面', y='期待得点', color='アウト',
        color_continuous_scale='Blues',
        text=df_p['期待得点'].round(3),
        title=f'{batter_name} vs {opponent} — 全 24 場面',
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(
        xaxis_tickangle=-45, height=420,
        margin=dict(l=20, r=20, t=50, b=130),
        showlegend=False, coloraxis_showscale=False,
    )
    return fig


def plot_career_trend(df_career):
    """年度別成績の推移（打率・出塁率・長打率・OPS・wOBA）"""
    fig = go.Figure()
    for col, color in [('打率', '#1f77b4'), ('出塁率', '#ff7f0e'),
                       ('長打率', '#2ca02c'), ('OPS', '#d62728'), ('wOBA', '#9467bd')]:
        if col not in df_career.columns:
            continue
        fig.add_trace(go.Scatter(
            x=df_career['年度'], y=df_career[col],
            mode='lines+markers', name=col, line=dict(color=color),
        ))
    fig.update_layout(
        title=dict(text='年度別成績の推移', y=0.97), xaxis_title='年度', yaxis_title='値',
        xaxis=dict(dtick=1), height=360,
        margin=dict(l=20, r=20, t=80, b=20),
        legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0),
    )
    return fig


# ============================================================
# 実測データ（df_team_batting_stats）を選手名で絞り込むヘルパー
#   単純な文字列一致だと、全角/半角・空白・中黒などの表記ゆれで
#   「対戦データ（nf3）はあるのに実測データが出ない」不具合が起きるため、
#   必ず normalize_name() で正規化してから比較する。
# ============================================================
def filter_team_batting_stats_by_batter(df_team_batting_stats: pd.DataFrame, batter: str) -> pd.DataFrame:
    if df_team_batting_stats.empty:
        return df_team_batting_stats
    batter_key = normalize_name(batter)
    name_keys  = df_team_batting_stats['選手名'].apply(normalize_name)
    return df_team_batting_stats[name_keys == batter_key]


# ============================================================
# 投手の成績（data/all_pitchers.csv）
# ============================================================
def _ip_str(ip) -> str:
    """投球回の実数（68.333）を野球の表記（68.1）に戻す"""
    if ip is None or pd.isna(ip):
        return 'N/A'
    whole = int(ip + 1e-9)
    outs  = int(round((ip - whole) * 3))
    if outs == 3:
        whole, outs = whole + 1, 0
    return f'{whole}.{outs}'


def _fmt(v, f: str = '{:.2f}') -> str:
    return 'N/A' if v is None or pd.isna(v) else f.format(v)


def _int_str(v) -> str:
    return 'N/A' if v is None or pd.isna(v) else str(int(v))


def page_pitcher_section(df_pitchers, opponent: str | None = None, type_model: dict | None = None):
    st.divider()
    st.subheader('🧢 投手の成績')
    render_pitcher_stats(df_pitchers, opponent, key_prefix='main_pitcher', type_model=type_model)


def player_id_of(type_model: dict | None, name_key: str, team) -> str | None:
    """選手（nf3 の名前・球団）→ スポナビの選手ID（選手マスタ data/players.csv で照合。同名の別人は球団で選ぶ）"""
    players = (type_model or {}).get('players')
    if players is None or players.empty:
        return None
    m = players[players['選手名_key'] == name_key]
    if len(m) > 1:
        same = m[m['球団'].map(normalize_team_name) == normalize_team_name(team)]
        m = same if not same.empty else m
    return None if m.empty else normalize_player_id(m.iloc[0]['選手ID'])


def render_pitcher_stats(df_pitchers, opponent: str | None = None, key_prefix: str = 'pitcher',
                         type_model: dict | None = None):
    if df_pitchers is None or df_pitchers.empty:
        st.caption('投手データがありません。手元で `python pitcher_scraper.py` を実行して取得してください。')
        return

    tot = df_pitchers[df_pitchers['区分種別'] == '通算'].copy()
    if tot.empty:
        st.caption('投手の通算成績がありません。投手データを更新してください。')
        return

    tot['ラベル'] = tot['選手名'] + '（' + tot['球団'].astype(str) + '）'
    tot = tot.sort_values(['球団', '選手名'])

    # 打者の対戦相手（球団）の投手に絞る。打者はその球団の投手と対戦するため
    only_opp = False
    if opponent:
        only_opp = st.checkbox(
            f'対戦相手（{opponent}）の投手に絞る', value=True, key=f'{key_prefix}_only_opp',
        )
    cand = tot
    if only_opp:
        opp_norm = normalize_team_name(opponent)
        narrowed = tot[tot['球団'].apply(normalize_team_name) == opp_norm]
        if narrowed.empty:
            st.caption(f'{opponent} の投手データが見つかりません。全球団から選べます。')
        else:
            cand = narrowed

    query = st.text_input('🔍 投手名を入力', key=f'{key_prefix}_query')
    if query:
        cand = cand[cand['選手名'].map(lambda x: name_matches(query, x))]
    if cand.empty:
        st.warning(f'「{query}」に一致する投手が見つかりません。')
        return

    labels = cand['ラベル'].tolist()
    label = st.selectbox('投手を選択', labels, index=_first_index(labels, query, f'{key_prefix}_select'),
                         placeholder='投手を選んでください', key=f'{key_prefix}_select')
    if label is None:
        return
    sel   = cand[cand['ラベル'] == label].iloc[0]
    mine  = df_pitchers[(df_pitchers['選手名_key'] == sel['選手名_key'])
                        & (df_pitchers['TM'] == sel['TM'])]

    arm = sel.get('腕')
    arm_txt = f'　{arm}投げ' if isinstance(arm, str) and arm else ''
    st.markdown(f"**{sel['選手名']}**　{sel['球団']}{arm_txt}")

    a1, a2, a3, a4 = st.columns(4)
    a1.metric('防御率', _fmt(sel['防御率']))
    a2.metric('投球回', _ip_str(sel['投球回']))
    a3.metric(f"登板（先発 {_int_str(sel['先発'])}・救援 {_int_str(sel['救援'])}）", _int_str(sel['試合']))
    a4.metric('被打者', _int_str(sel['被打者']))

    b1, b2, b3, b4 = st.columns(4)
    b1.metric('K%',  _fmt(sel['K%'] * 100, '{:.1f}%'))
    b2.metric('BB%', _fmt(sel['BB%'] * 100, '{:.1f}%'))
    b3.metric('WHIP', _fmt(sel['WHIP']))
    b4.metric('FIP',  _fmt(sel['FIP']))
    st.caption('FIP は全投手の通算から求めた定数で補正しており、防御率と同じ目盛りで比べられます。')

    show_cols = ['区分名', '試合', '投球回', '被安', '被本', '三振', '四球', '死球',
                 '自責', '防御率', 'K%', 'BB%', 'WHIP', 'FIP']

    def split_table(kind: str) -> pd.DataFrame:
        d = mine[mine['区分種別'] == kind].sort_values('投球回', ascending=False).copy()
        d['投球回'] = d['投球回'].apply(_ip_str)
        for c in ('K%', 'BB%'):
            d[c] = (d[c] * 100).round(1)
        for c in ('防御率', 'WHIP', 'FIP'):
            d[c] = d[c].round(2)
        return d[[c for c in show_cols if c in d.columns]].reset_index(drop=True)

    tab_year, tab_opp, tab_std = st.tabs([f'年度別成績（2023〜{CURRENT_SEASON}年）', '対戦相手別', '球場別'])
    with tab_year:
        pid = player_id_of(type_model, sel['選手名_key'], sel['球団'])
        d = pitcher_years((type_model or {}).get('yearly'), pid)
        if d.empty:
            st.caption('年度別の成績データが見つかりません（選手マスタに登録がない投手は表示できません）。')
        else:
            for c in ('K%', 'BB%'):
                d[c] = d[c].round(1)
            for c in ('被打率', '被wOBA'):
                d[c] = d[c].round(3)
            st.dataframe(d, width='stretch', hide_index=True,
                         column_config={'年度': st.column_config.NumberColumn(format='%d')})
            if d['年度'].nunique() >= 2:
                fig = go.Figure()
                for col, color in [('K%', '#d62728'), ('BB%', '#1f77b4')]:
                    fig.add_trace(go.Scatter(x=d['年度'], y=d[col], mode='lines+markers', name=col,
                                             line=dict(color=color)))
                fig.add_trace(go.Scatter(x=d['年度'], y=d['被wOBA'], mode='lines+markers', name='被wOBA',
                                         line=dict(color='#9467bd'), yaxis='y2'))
                lo = min(0.25, float(d['被wOBA'].min()) - 0.02)
                hi = max(0.35, float(d['被wOBA'].max()) + 0.02)
                fig.update_layout(title=dict(text='年度別の推移', y=0.97), height=340,
                                  xaxis=dict(dtick=1, title='年度'), yaxis=dict(title='%', rangemode='tozero'),
                                  yaxis2=dict(title='被wOBA', overlaying='y', side='right', showgrid=False,
                                              range=[lo, hi], tickformat='.3f'),
                                  margin=dict(l=20, r=20, t=80, b=20),
                                  legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0))
                st.plotly_chart(fig, width='stretch')
            st.caption('2023〜2025年は NPB 公式、2026年は一球速報のプレーバイプレー（レギュラーシーズン）から数えています。'
                       'K%・BB% は対戦打者に対する割合（四球は敬遠を含む）、被wOBA は NPB 2026 年の係数です。'
                       '過去の年は選手の対応がとれた分だけ表示します。')
    with tab_opp:
        d = split_table('対戦相手')
        if d.empty:
            st.caption('対戦相手別のデータがありません（個別ページを取得できていない可能性があります）。')
        else:
            st.dataframe(d, width='stretch')
    with tab_std:
        d = split_table('球場')
        if d.empty:
            st.caption('球場別のデータがありません（個別ページを取得できていない可能性があります）。')
        else:
            st.dataframe(d, width='stretch')
    st.caption('※ 対戦相手別・球場別の K%・BB% は、被打者を「3×投球回＋被安＋四球＋死球」で'
               '推定した概算です。投球回が少ないと数値が大きくぶれます。')


# ============================================================
# 打者の個人成績（メインページ・選手成績ページ共通）
# ============================================================
def render_batter_stats(batter, df_woba, df_career, df_team_batting_stats, df_season=None, type_model=None):
    tabs = st.tabs([f'年度別成績（2023〜{CURRENT_SEASON}年）', '今シーズン（対戦相手別 wOBA）',
                    '対戦球団別（実測打率・得点期待値）'])
    tab_year, tab_recent, tab_real = tabs

    with tab_year:
        # 今シーズンの成績（大きな数字）と、過去3年＋今シーズンの表・推移をまとめて見る（2026-12-17）
        mine = pd.DataFrame()
        if df_season is not None and not df_season.empty:
            mine = df_season[df_season['選手名_key'] == normalize_name(batter)].sort_values('打席', ascending=False)
        # 過去の年の敬遠はプレーバイプレーから数える（NPB の年度別成績に敬遠の列がないため）
        pid = player_id_of(type_model, normalize_name(batter), mine['球団'].iloc[0] if not mine.empty else None)
        yearly = (type_model or {}).get('yearly')
        past_ibb = ({} if pid is None or yearly is None else
                    yearly[(yearly['役割'] == '打者') & (yearly['選手ID'] == pid)].set_index('年')['敬遠'].to_dict())
        years = batter_years(get_player_career(df_career, batter), mine, past_ibb)
        if years.empty:
            st.caption('年度別の成績データが見つかりません。')
        else:
            now = years[years['年度'] == CURRENT_SEASON]
            if not now.empty:
                render_season_metrics(now.iloc[0])
            show = years.copy()
            for c in ('打率', '出塁率', '長打率', 'OPS', 'wOBA'):
                show[c] = show[c].round(3)
            for c in ('試合', '打席', '打数', '安打', '二塁打', '三塁打', '本塁打', '打点', '盗塁', '四球', '敬遠', '死球', '三振'):
                show[c] = show[c].round().astype('Int64')
            st.dataframe(show, width='stretch', hide_index=True,
                         column_config={'年度': st.column_config.NumberColumn(format='%d')})
            if years['年度'].nunique() >= 2:
                per_year = years.sort_values('打席').groupby('年度').tail(1).sort_values('年度')
                st.plotly_chart(plot_career_trend(per_year), width='stretch')
            note = (f'2023〜2025年は NPB の年度別成績、{CURRENT_SEASON}年は対戦相手別成績（nf3）の合計です。'
                    'wOBA はどの年も成績一覧と同じ式（NPB 2026 年の係数、敬遠は除く）で計算し直しているので、年どうしで比べられます。'
                    '過去の年の敬遠はプレーバイプレーから数えた数です。')
            if years.loc[years['年度'] < CURRENT_SEASON, '敬遠'].isna().any():
                note += '敬遠が空欄の年は数が分からないので 0 として計算しています（wOBA がわずかに高めになります）。'
            if years.groupby('年度').size().max() > 1:
                note += '移籍した年は球団ごとに行が分かれます（グラフと上の数字は打席の多い球団）。'
            st.caption(note)

    with tab_recent:
        # メインページの打者名は一球速報の表記（姓と名の間に空白）なので、正規化した名前で照合する
        df_b = (df_woba[df_woba['選手名_key'] == normalize_name(batter)][['区分名','打席','wOBA']]
                .query('打席 >= 10').sort_values('wOBA', ascending=False))
        df_b['wOBA'] = df_b['wOBA'].round(3)
        df_b.columns = ['対戦相手','打席数','wOBA']
        if df_b.empty:
            st.caption('対戦相手別データ（打席10以上）がありません。')
        else:
            st.dataframe(df_b, width='stretch')

    with tab_real:
        df_r = (filter_team_batting_stats_by_batter(df_team_batting_stats, batter)
                [['対戦球団','打席','打数','安打','打率','得点期待値']]
                .sort_values('得点期待値', ascending=False))
        if df_r.empty:
            st.caption('実測データ（プレーバイプレー）がありません。')
        else:
            st.dataframe(df_r, width='stretch')
            st.caption('打率・得点期待値は標本数が少ない（打席5未満）場合 N/A になります。')


# ============================================================
# 今シーズンの成績（個人・一覧）
# ============================================================
BATTER_LB_COLS  = ['選手名', '球団', '試合', '打席', '打数', '安打', '本塁', '打点', '盗塁',
                   '四球', '三振', '打率', '出塁率', '長打率', 'OPS', 'wOBA']
PITCHER_LB_COLS = ['選手名', '球団', '腕', '試合', '先発', '救援', '投球回', '被打者',
                   '防御率', 'K%', 'BB%', 'WHIP', 'FIP']
LOWER_IS_BETTER = {'防御率', 'FIP', 'WHIP', 'BB%'}


def render_season_metrics(r: pd.Series) -> None:
    """今シーズンの打撃成績を大きな数字で表示する（batter_years の1行）"""
    def rate(name):
        return 'N/A' if pd.isna(r.get(name)) else f'{r[name]:.3f}'

    def cnt(name):
        return 'N/A' if pd.isna(r.get(name)) else _int_str(r[name])

    st.markdown(f'**{CURRENT_SEASON}年**')
    a1, a2, a3, a4 = st.columns(4)
    a1.metric('打率', rate('打率'))
    a2.metric('出塁率', rate('出塁率'))
    a3.metric('長打率', rate('長打率'))
    a4.metric('OPS', rate('OPS'))
    b1, b2, b3, b4 = st.columns(4)
    b1.metric('wOBA', rate('wOBA'))
    b2.metric('本塁打', cnt('本塁打'))
    b3.metric('打点', cnt('打点'))
    b4.metric('盗塁', cnt('盗塁'))


def render_season_leaderboard(df_season, df_pitchers):
    """今シーズンの打者・投手の成績一覧（列の見出しをクリックして並べ替えも可能）"""
    sub_b, sub_p = st.tabs(['🏏 打者', '⚾ 投手'])

    with sub_b:
        if df_season is None or df_season.empty:
            st.caption('打者の成績データがありません。手元で `python batter_scraper.py` を実行して取得してください。')
        else:
            teams = sorted(df_season['球団'].dropna().astype(str).unique().tolist())
            c1, c2, c3 = st.columns(3)
            team   = c1.selectbox('球団', ['全球団'] + teams, key='lb_b_team')
            min_pa = c2.number_input('最低打席数', min_value=0, max_value=800, value=100,
                                     step=10, key='lb_b_minpa')
            sort_opts = [c for c in ('OPS', 'wOBA', '打率', '出塁率', '長打率', '本塁', '打点', '盗塁', '打席')
                         if c in df_season.columns]
            sort_col = c3.selectbox('並べ替え', sort_opts, key='lb_b_sort')

            d = df_season[df_season['打席'] >= min_pa]
            if team != '全球団':
                d = d[d['球団'].astype(str) == team]
            if d.empty:
                st.caption('条件に合う打者がいません。')
            else:
                d = d.sort_values(sort_col, ascending=False, na_position='last')
                show = d[[c for c in BATTER_LB_COLS if c in d.columns]].copy()
                for c in ('打率', '出塁率', '長打率', 'OPS', 'wOBA'):
                    if c in show.columns:
                        show[c] = show[c].round(3)
                st.dataframe(show.reset_index(drop=True), width='stretch', height=600)
                st.download_button(
                    '📥 CSV ダウンロード',
                    data=show.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig'),
                    file_name=f'{CURRENT_SEASON}_打者成績.csv', mime='text/csv', key='lb_b_dl',
                )
            st.caption('対戦相手別成績の合計から計算しています。セ・リーグは投手の打席も含まれるため、'
                       '最低打席数で絞って見てください。')

    with sub_p:
        tot = None
        if df_pitchers is not None and not df_pitchers.empty:
            tot = df_pitchers[df_pitchers['区分種別'] == '通算']
        if tot is None or tot.empty:
            st.caption('投手の成績データがありません。手元で `python pitcher_scraper.py` を実行して取得してください。')
        else:
            teams = sorted(tot['球団'].dropna().astype(str).unique().tolist())
            c1, c2, c3 = st.columns(3)
            team   = c1.selectbox('球団', ['全球団'] + teams, key='lb_p_team')
            min_ip = c2.number_input('最低投球回', min_value=0, max_value=250, value=30,
                                     step=5, key='lb_p_minip')
            sort_opts = [c for c in ('防御率', 'FIP', 'WHIP', 'K%', 'BB%', '投球回', '試合')
                         if c in tot.columns]
            sort_col = c3.selectbox('並べ替え', sort_opts, key='lb_p_sort')

            d = tot[tot['投球回'] >= min_ip]
            if team != '全球団':
                d = d[d['球団'].astype(str) == team]
            if d.empty:
                st.caption('条件に合う投手がいません。')
            else:
                d = d.sort_values(sort_col, ascending=(sort_col in LOWER_IS_BETTER), na_position='last')
                show = d[[c for c in PITCHER_LB_COLS if c in d.columns]].copy()
                show['投球回'] = show['投球回'].apply(_ip_str)
                for c in ('K%', 'BB%'):
                    if c in show.columns:
                        show[c] = (show[c] * 100).round(1)
                for c in ('防御率', 'WHIP', 'FIP'):
                    if c in show.columns:
                        show[c] = show[c].round(2)
                st.dataframe(show.reset_index(drop=True), width='stretch', height=600)
                st.download_button(
                    '📥 CSV ダウンロード',
                    data=show.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig'),
                    file_name=f'{CURRENT_SEASON}_投手成績.csv', mime='text/csv', key='lb_p_dl',
                )
            st.caption('通算成績（リーグ戦＋交流戦）です。防御率・FIP・WHIP・BB% は小さいほど良いので、'
                       'それらで並べ替えると小さい順になります。')


# ============================================================
# 選手成績ページ: 打者・投手の成績を選んで閲覧する
# ============================================================
def page_players(df_woba, df_career, df_team_batting_stats, df_pitchers, df_season=None, type_model=None):
    st.title('👥 選手成績')
    st.caption('打者・投手を選んで成績を閲覧できます。')
    st.divider()

    tab_bat, tab_pit, tab_lb = st.tabs(['🏏 打者', '⚾ 投手', f'📋 {CURRENT_SEASON}年 成績一覧'])

    with tab_bat:
        names = df_woba[['選手名', '選手名_key']].drop_duplicates()

        # 所属球団（2026年の成績の球団。移籍した選手は打席の多い方）で絞り込めるようにする
        per_team = df_woba.groupby(['選手名_key', '球団'])['打席'].sum().reset_index()
        per_team = per_team.sort_values('打席').groupby('選手名_key').tail(1)
        team_of = dict(zip(per_team['選手名_key'], per_team['球団'].map(normalize_team_name)))
        names = names.assign(所属=names['選手名_key'].map(team_of))

        col_t, col_q = st.columns(2)
        with col_t:
            teams = sorted(names['所属'].dropna().unique().tolist())
            team_sel = st.selectbox('球団（所属）', ['全球団'] + teams, key='players_team')
        with col_q:
            query = st.text_input('🔍 選手名を入力', key='players_batter_query')

        pool = names if team_sel == '全球団' else names[names['所属'] == team_sel]
        candidates = sorted(pool['選手名'].unique().tolist())
        if query:
            candidates = [b for b in candidates if name_matches(query, b)]

        if not candidates:
            st.warning('条件に一致する選手が見つかりません。')
        else:
            batter = st.selectbox('選手を選択', candidates, index=_first_index(candidates, query, 'players_batter_select'),
                                  placeholder='選手を選んでください', key='players_batter_select')
        if candidates and batter is None:
            st.info('選手名を入力するか、一覧から選手を選んでください。')
        elif candidates:
            team = team_of.get(normalize_name(batter))
            st.markdown(f'### {batter}' + (f'　{team}' if team else ''))
            render_batter_stats(batter, df_woba, df_career, df_team_batting_stats, df_season, type_model)
        st.caption(f'所属球団は{CURRENT_SEASON}年の成績（nf3）の球団です（移籍した選手は打席の多い方）。')

    with tab_pit:
        render_pitcher_stats(df_pitchers, None, key_prefix='players_pitcher', type_model=type_model)

    with tab_lb:
        render_season_leaderboard(df_season, df_pitchers)


# ============================================================
# メインページ: 得点期待値予測 + 選手個人成績
# ============================================================
def _first_index(options, query, key) -> None:
    """選手の選択欄の初期値: 最初は空欄。検索で1人に絞れたときだけ、その選手を選んだ状態にする
    （key 付きの selectbox は選択肢が変わっても index が反映されないため、session_state で選ぶ）"""
    if query and len(options) == 1 and st.session_state.get(key) not in options:
        st.session_state[key] = options[0]
    return None


def _form_caption(f: dict | None, role: str, season_raw=None) -> str:
    """
    直近の成績からの調子の判定を1行で。
    判定の基準は「シーズンの wOBA をリーグ平均へ寄せた値」なので、生の値（条件別 wOBA ページと同じ）と並べて書く。
    """
    if not f:
        return '直近の成績: データなし'
    unit = '試合' if role == '打者' else '登板'
    label = 'wOBA' if role == '打者' else '被wOBA'
    rec = f"{f['直近wOBA']:.3f}" if pd.notna(f['直近wOBA']) else '—'
    season = (f"シーズン {season_raw:.3f}（リーグ平均へ寄せると {f['シーズンwOBA']:.3f}）"
              if season_raw is not None and pd.notna(season_raw) else f"シーズン（リーグ平均へ寄せた値）{f['シーズンwOBA']:.3f}")
    pa_label = '打席' if role == '打者' else '対戦打者'
    return (f"直近 {int(f['直近試合数'])} {unit}（{pa_label} {int(f['直近打席'])}）の {label} {rec}"
            f"／{season} → 判定: **{f['調子']}**（選んだときだけ使います）")


def page_main(re24, counts, df_woba, league_avg, n_games, n_pa, df_career, df_team_runs,
              df_team_batting_stats, df_situational_stats, df_pitchers=None, df_season=None,
              type_model=None):
    st.title('⚾ 得点期待値予測')
    if type_model is None:
        st.error('相性モデルを作れませんでした（打席データに打者ID・投手ID の列がありません）。'
                 '手元で `python scraper.py --refetch` を実行してください。')
        st.stop()
    lg = type_model['lg']
    st.caption(f'{CURRENT_SEASON}年レギュラーシーズン {n_games} 試合 / {n_pa:,} 打席（機械学習の学習と RE24 には'
               f' 2023〜2025年の試合も使う）  |  {CURRENT_SEASON}年のリーグ平均 wOBA: {lg:.3f}')
    st.divider()

    # ---- 選手名テキスト入力（インクリメンタルサーチ） ----
    # 打者の一覧は一球速報に打席のある選手（予測に使うデータと同じ）。nf3 の打者一覧には
    # 近本・源田・谷川原の3人が入っていないため、nf3 からは作らない（2026-11-26）
    all_batters = (sorted(type_model['batters']['選手名'].dropna().unique().tolist()) if type_model is not None
                   else sorted(df_woba['選手名'].unique().tolist()))
    query = st.text_input('🔍 選手名を入力')

    if query:
        candidates = [b for b in all_batters if name_matches(query, b)]
    else:
        candidates = all_batters

    if not candidates:
        st.warning(f'「{query}」に一致する選手が見つかりません。')
        return

    batter = st.selectbox('選手を選択', candidates, index=_first_index(candidates, query, 'batter_select'),
                          placeholder='選手を選んでください', key='batter_select')
    if batter is None:
        st.info('選手名を入力するか、一覧から選手を選ぶと予測を表示します。')
        return

    # ---- 選手プロフィール（所属球団）----
    # 球団は一球速報で最後に出場した試合の球団（2026年）。過去成績（2025年まで）は移籍・新人に対応できないので使わない
    batter_id = find_batter_id(type_model, batter)
    bt = type_model['batters']
    team = bt.at[batter_id, '球団'] if batter_id is not None and '球団' in bt.columns else None
    if not isinstance(team, str) or not team:
        team = normalize_team_name(get_player_current_team(df_career, batter))
    if team:
        st.markdown(f'**所属球団：{team}**（{CURRENT_SEASON}年）')

    st.divider()

    # ---- 場面設定 ----
    st.subheader('場面設定')
    col_opp, col_out = st.columns(2)
    with col_opp:
        # 自分の球団とは対戦しないので選択肢から除く
        opponents = [o for o in sorted(df_woba['区分名'].unique().tolist())
                     if not team or normalize_team_name(o) != team]
        opponent  = st.selectbox('対戦相手', opponents, key='opponent_select')
        # 対戦投手: 相手チームで学習データに登板した投手（対戦打者の多い順）
        team_w = team_pitcher_weights(type_model, opponent)
        tp = type_model['pitchers'].loc[list(team_w)].sort_values('対戦打者', ascending=False) if team_w else None
        ALL_P = '（指定しない：相手チームの投手全体）'
        p_options = [ALL_P] + (list(tp.index) if tp is not None else [])

        def _p_label(pid):
            if pid == ALL_P:
                return pid
            r = tp.loc[pid]
            arm = {'右': '右投', '左': '左投'}.get(r['投'], '?')
            return f"{r['選手名']}（{arm}・{'速球派' if r['速球派'] else '技巧派'}／対戦打者 {int(r['対戦打者'])}）"
        pitcher = st.selectbox('対戦投手', p_options, format_func=_p_label, key='pitcher_select')
    with col_out:
        out = st.radio('アウトカウント', [0, 1, 2],
                       format_func=lambda x: f'{x} アウト',
                       horizontal=True, key='out_radio')

    st.markdown('**ランナー状態**')
    rc1, rc2, rc3 = st.columns(3)
    r1 = rc1.checkbox('1塁', key='r1')
    r2 = rc2.checkbox('2塁', key='r2')
    r3 = rc3.checkbox('3塁', key='r3')
    runner = RUNNER_STR_MAP[(r1, r2, r3)]
    st.caption(f'選択中: **{runner}**')

    # ---- 調子（既定は普通。直近の成績からの判定は参考に表示） ----
    st.markdown('**調子**')
    fc1, fc2 = st.columns(2)
    with fc1:
        batter_form = st.radio(f'打者（{batter}）', FORM_LEVELS, index=1, horizontal=True, key='batter_form')
        st.caption(_form_caption(form_of(type_model.get('form'), '打者', batter_id), '打者',
                                 bt['wOBA'].get(batter_id) if batter_id is not None else None))
    with fc2:
        if pitcher == ALL_P:
            pitcher_form = st.radio(f'{opponent} の投手陣', FORM_LEVELS, index=1, horizontal=True,
                                    key='pitcher_form')
            st.caption('投手を選ぶと、直近の登板からの判定を表示します。')
        else:
            pitcher_form = st.radio(f"投手（{tp.loc[pitcher, '選手名']}）", FORM_LEVELS, index=1,
                                    horizontal=True, key='pitcher_form')
            st.caption(_form_caption(form_of(type_model.get('form'), '投手', pitcher), '投手',
                                     tp.at[pitcher, '被wOBA']))
    st.caption(f'好調・不調は、出塁する結果（四死球・安打）の確率を打者は ±{FORM_RATE:.0%}、投手は逆向きに補正します'
               '（アウトの確率で合計を 100% に戻す）。'
               '2026年のデータでは、直近の調子が次の試合の成績を当てる効果は確認できていません（参考機能）。')

    st.divider()

    # ---- ホーム/ビジター（機械学習の特徴量。指定しなければ両方の平均） ----
    hv_sel = st.radio(f'{batter} のチーム', ['指定しない', 'ホーム', 'ビジター'], horizontal=True, key='cond_hv')
    hv = None if hv_sel == '指定しない' else hv_sel

    st.divider()

    # ---- 機械学習（勾配ブースティング）による予測（2026-12-17 からメインの予測） ----
    weights = team_w if pitcher == ALL_P else {pitcher: 1.0}
    if batter_id is None:
        st.warning(f'※ {batter} は一球速報に打席がないため予測できません。')
        st.stop()
    mlm = load_ml_model(type_model, len(type_model['runs']), CODE_VERSION)
    df_ml = _ml_predict_24(mlm, type_model, batter_id, weights, hv, batter_form, pitcher_form)
    row = df_ml[(df_ml['アウト'] == out) & (df_ml['ランナー'] == runner)].iloc[0]
    res = predict_type_one(re24, type_model, batter_id, weights, out, runner, batter_form, pitcher_form)

    st.subheader('📊 予測結果（機械学習）')
    m1, m2, m3 = st.columns(3)
    m1.metric('基礎 RE24', f"{row['基礎RE24']:.3f}", help='この場面（アウト・走者）の平均得点。打者・投手を考えない')
    m2.metric('期待得点', f"{row['機械学習の期待得点']:.3f}",
              delta=f"{row['機械学習の期待得点'] - row['基礎RE24']:+.3f}",
              help='この打者がこの場面でこの投手と対戦したときの、イニング終了までの期待得点')
    m3.metric('この打席の得点価値', f"{row['得点価値']:+.3f}",
              help='Σ 結果の確率 × その場面でその結果が出たときの得点価値（ΔRE）の平均。プラスなら平均的な打者より得点が入りやすい')

    t1, t2, t3 = st.columns(3)
    cb = ml.cluster_of(mlm, '打者', batter_id)
    text_metric(t1, '打者のタイプ', f"{res['打者タイプ'] or '不明'}／{cb['名前'] if cb else '不明'}", key='bat_type',
                help='左右 × 長打型/巧打型 ／ k-means で成績の特徴から分けたクラスター')
    if pitcher == ALL_P:
        text_metric(t2, '投手のタイプ', f'{opponent} の投手全体', key='pit_type', help='登板の多さで重み付けした平均')
    else:
        cp = ml.cluster_of(mlm, '投手', pitcher)
        text_metric(t2, '投手のタイプ', f"{res['投手タイプ'] or '不明'}／{cp['名前'] if cp else '不明'}", key='pit_type',
                    help='左右 × 速球派/技巧派 ／ k-means のクラスター')
    # 相手の投手陣・守備の強さの目安として、相手チームの1試合平均失点を出す
    avg_ra, n_team_games = get_team_avg_runs_allowed(df_team_runs, opponent)
    t3.metric(f'{opponent} の1試合平均失点',
              f'{avg_ra:.2f}' if avg_ra is not None else 'N/A',
              help=(f'レギュラーシーズン {n_team_games} 試合の平均。相手の投手陣・守備の強さの目安'
                    if n_team_games else 'データなし'))

    probs = row[[ml.EVENT_LABEL[e] for e in ml.EVENTS]].astype(float)
    fig_p = go.Figure(go.Bar(x=probs.index, y=probs.values, text=[f'{v:.1%}' for v in probs.values],
                             textposition='outside', marker_color='#0F4C5C'))
    fig_p.update_layout(title=f'この打席の結果の確率（{out}アウト・{runner}）', yaxis_tickformat='.0%',
                        height=300, margin=dict(l=20, r=20, t=50, b=30))
    st.plotly_chart(fig_p, width='stretch')

    # ---- 計算の内訳（確率 × 場面ごとの得点価値） ----
    val = mlm['value'][out, RUNNER_MAP.get(runner if runner != '走者なし' else '', 0)]
    bd = pd.DataFrame({'結果': probs.index, '確率': probs.values, 'その場面での得点価値': val})
    bd['寄与'] = bd['確率'] * bd['その場面での得点価値']
    with st.expander('計算の内訳（確率 × その場面での得点価値）'):
        st.dataframe(bd, hide_index=True, width='stretch', column_config={
            '確率': st.column_config.NumberColumn(format='percent'),
            'その場面での得点価値': st.column_config.NumberColumn(format='%+.3f'),
            '寄与': st.column_config.NumberColumn(format='%+.4f')})
        st.caption(f"得点価値（ΔRE）= 打席後の場面の RE24 − 打席前の RE24 ＋ その打席で入った得点の、場面 × 結果ごとの平均。"
                   f"寄与の合計 {bd['寄与'].sum():+.3f} がこの打席の得点価値、RE24 {row['基礎RE24']:.3f} に足したものが期待得点")
    st.caption('勾配ブースティング（scikit-learn）で、打者・投手の結果の割合（2023〜2025年も重み付き）、左右、アウト・走者、'
               'ホーム/ビジター、クラスターから1打席の結果7種類の確率を予測しています（学習: 2023〜2026年の約26万打席）。'
               '「予測の検証」ページで、ほかの機械学習モデルとの比較と実際の結果との比較が見られます。'
               + ('' if hv else 'ホーム/ビジターは両方の平均です。'))

    # ---- 投手の成績 ----
    if pitcher != ALL_P:
        pr = tp.loc[pitcher]
        velo = f"{pr['速球']:.1f} km/h" if pd.notna(pr['速球']) else '—'
        st.caption(f"投手 {pr['選手名']}: 対戦打者 {int(pr['対戦打者'])}、被 wOBA {pr['被wOBA']:.3f}、"
                   f"奪三振率 {pr['K%']:.1%}、速球の平均 {velo}")
    with st.expander('参考: 打者タイプ × 投手タイプの相性表'):
        st.caption('数値はタイプ同士の対戦で、打者・投手の実力から期待される wOBA との差（×1000）。'
                   'プラスなら打者有利。打席の少ないマスは 0 に近づけている（ベイズ収縮）。')
        mt = (type_model['matchup'] * 1000).round(1)
        st.dataframe(mt.style.background_gradient(cmap='RdYlGn', vmin=-30, vmax=30), width='stretch')
        st.caption('各マスの打席数')
        st.dataframe(type_model['matchup_n'], width='stretch')
        prm = type_model['params']
        st.caption(f"長打型 = ISO {prm['ISO境目']:.3f} 以上（ISO = 長打の余分な塁打 ÷ 打数）。"
                   '速球派 = 速球の平均球速と奪三振率の z 値の平均が 0 以上。'
                   '両打の打者は投手の逆側の打席として数える。')
    with st.expander('参考: クラスター（k-means）の中身'):
        for role, c in (('打者', mlm['cluster_b']), ('投手', mlm['cluster_p'])):
            sil = c['silhouette'][c['k']]
            st.caption(f"{role}: {c['k']} グループ（シルエット係数 {sil:.2f}。0.2 前後なのでグループの境目ははっきりしない）")
            st.dataframe(c['centers'].round(3), width='stretch')

    # ---- 対戦球団ごとの実測打率・得点期待値（状況別ではない） ----
    row = filter_team_batting_stats_by_batter(df_team_batting_stats, batter)
    row = row[row['対戦球団'] == opponent]
    if not row.empty:
        r = row.iloc[0]
        e1, e2, e3 = st.columns(3)
        e1.metric(f'実測打率 vs {opponent}',
                 f"{r['打率']:.3f}" if r['打率'] is not None else 'N/A')
        e2.metric(f'実測得点期待値 vs {opponent}',
                 f"{r['得点期待値']:.3f}" if r['得点期待値'] is not None else 'N/A')
        e3.metric('実測打席数（対戦球団）', f"{int(r['打席'])}")
        st.caption(f'※ {CURRENT_SEASON}年の実際のプレーバイプレーから集計した数値（アウト・ランナー状況は区切らない）')
    else:
        st.caption(f'{batter} vs {opponent} の実測データがありません。')

    st.divider()

    # ---- RE24 ヒートマップ ----
    st.subheader('🗺 RE24 行列')
    st.caption('2026年と2023〜2025年のレギュラーシーズンの打席から計算（過去の年ほど軽く数える: 2025年 × 0.5、2024年 × 0.25、'
               '2023年 × 0.125）。サンプル数は重みを掛ける前の打席数')
    hl_runner = runner if runner != '走者なし' else ''
    st.plotly_chart(plot_re24_heatmap(re24, out, hl_runner), width='stretch')
    with st.expander('各マスのサンプル数'):
        st.dataframe(
            pd.DataFrame(counts, index=['0アウト','1アウト','2アウト'], columns=RUNNER_LABEL),
            width='stretch',
        )

    # ---- 状況別の実測打率・得点期待値（球団を問わず全体） ----
    st.subheader('📐 状況別 実測打率・得点期待値')
    st.caption(f'{CURRENT_SEASON}年のレギュラーシーズンの実際のプレーバイプレーから集計（全対戦相手。標本数が少ない場面は N/A）。'
               '上の RE24 は 2023〜2025年も含むので、得点期待値は少し違う')
    st.dataframe(
        df_situational_stats.style.background_gradient(
            subset=['打率', '得点期待値'], cmap='RdYlGn',
        ),
        width='stretch', height=320,
    )

    st.divider()

    # ---- 全24場面 ----
    vs_label = opponent if pitcher == ALL_P else f"{opponent}・{tp.loc[pitcher, '選手名']}"
    st.subheader(f'📋 {batter} vs {vs_label} — 全 24 場面')
    df_show = df_ml[['アウト', 'ランナー', '基礎RE24', '機械学習の期待得点', '得点価値']
                    + [ml.EVENT_LABEL[e] for e in ml.EVENTS]].rename(columns={'機械学習の期待得点': '期待得点'})
    tab_chart, tab_table = st.tabs(['グラフ', 'テーブル'])
    with tab_chart:
        st.plotly_chart(plot_24_bar(df_show, batter, vs_label), width='stretch')
    with tab_table:
        st.dataframe(
            df_show.style.background_gradient(subset=['基礎RE24', '期待得点'], cmap='RdYlGn', vmin=0)
            .format({c: '{:.3f}' for c in ['基礎RE24', '期待得点']} | {'得点価値': '{:+.3f}'}
                    | {ml.EVENT_LABEL[e]: '{:.1%}' for e in ml.EVENTS}),
            width='stretch', height=600,
        )
        st.download_button(
            '📥 CSV ダウンロード',
            data=df_show.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig'),
            file_name=f'{batter}_vs_{vs_label}_期待得点.csv',
            mime='text/csv',
        )

    st.divider()

    # ---- 選手個人成績 ----
    st.subheader(f'👤 {batter} の個人成績')

    render_batter_stats(batter, df_woba, df_career, df_team_batting_stats, df_season, type_model)

    # ---- 投手の成績 ----
    page_pitcher_section(df_pitchers, opponent, type_model)


# ============================================================
# 試合シミュレーションページ（game_sim.py）
# ============================================================
SIM_TEAMS = ['巨人', 'ヤクルト', 'ＤｅＮＡ', '中日', '阪神', '広島',
             'ソフトバンク', '日本ハム', 'オリックス', '楽天', '西武', 'ロッテ']


def _sim_team_inputs(sim, type_model, side: str, label: str, team_default: int, auto_form: bool):
    """片方のチームのスタメン・先発・調子の入力欄。{'team', 'lineup', 'sp', 'batter_forms', 'sp_form'} を返す"""
    teams = [t for t in SIM_TEAMS if t in sim['team_starters']] or sorted(sim['team_starters'])
    names = sim['names']
    forms = type_model.get('form')
    st.markdown(f'#### {label}')
    team = st.selectbox('球団', teams, index=min(team_default, len(teams) - 1), key=f'sim_team_{side}')

    sps = list(sim['team_starters'].get(team, {}))
    def _sp_label(pid):
        n = sim['team_starters'][team][pid]
        return f"{names.get(pid, pid)}（先発 {n} 試合）"
    sp = st.selectbox('先発投手', sps, format_func=_sp_label, key=f'sim_sp_{side}_{team}')
    sp_auto = (form_of(forms, '投手', sp) or {}).get('調子', '普通')
    sp_form = st.radio('先発の調子', FORM_LEVELS, index=FORM_LEVELS.index(sp_auto if auto_form else '普通'),
                       horizontal=True, key=f'sim_spform_{side}_{team}_{sp}_{auto_form}')

    batters = game_sim.team_batters(sim, team)
    default = list(game_sim.last_lineup(sim, team) or batters[:9])
    # 最後の試合が DH なし（先発投手が打順に入っていた）なら、その打順に選んだ先発投手を入れる
    sp_slot = game_sim.last_lineup_pitcher_slot(sim, team)
    if sp_slot is not None:
        default[sp_slot] = sp
    st.caption('打順（既定は今季最後の試合のスタメン）'
               + ('。DH なしの試合だったので、投手の打順には選んだ先発投手が入ります' if sp_slot is not None else ''))
    lineup, bforms = [], []
    for i in range(9):
        c1, c2 = st.columns([3, 2])
        opts = batters if default[i] in batters else [default[i]] + batters
        # 投手の打順は、先発投手を選び直したら入れ替わるように key に先発投手を含める
        key = f'sim_bat_{side}_{team}_{i}' + (f'_{sp}' if i == sp_slot else '')
        with c1:
            pid = st.selectbox(f'{i + 1}番', opts, index=opts.index(default[i]),
                               format_func=lambda x: names.get(x, x), key=key)
        auto = (form_of(forms, '打者', pid) or {}).get('調子', '普通')
        with c2:
            f = st.selectbox('調子', FORM_LEVELS, index=FORM_LEVELS.index(auto if auto_form else '普通'),
                             key=f'sim_bform_{side}_{team}_{i}_{pid}_{auto_form}', label_visibility='collapsed')
        lineup.append(pid)
        bforms.append(f)
    return {'team': team, 'lineup': lineup, 'sp': sp, 'batter_forms': bforms, 'sp_form': sp_form}


def page_simulation(type_model):
    st.title('🎮 試合シミュレーション')
    if type_model is None or 'sim' not in type_model:
        st.error('シミュレーション用のモデルを作れませんでした（打席データに打者ID・投手ID の列がありません）。')
        return
    sim = type_model['sim']
    st.caption('スタメンと先発投手を入れると、1打席ずつの結果を確率で引いて試合を何度も繰り返し、勝率と予想スコアを出します。'
               '打者・投手の成績（三振・四死球・単打・長打・本塁打の割合。今季に 2023〜2025年を重み付きで足す）、'
               '打者タイプ × 投手タイプの相性、調子を使います。先発は今季の先発での対戦打者数で降板し、その後は救援陣が投げます'
               '（7回以降・点差3点以内は、今季その場面で投げた勝ちパターン中心の救援陣）。')

    auto_form = st.toggle('調子を直近の成績から自動で設定する（オフ = 全員「普通」）', value=False, key='sim_auto_form')
    bp_mode = st.radio('救援の起用', ['シーズンの起用', '短期決戦（ポストシーズン）'], horizontal=True, key='sim_bullpen',
                       help='シーズンの起用: 7回以降・点差3点以内は今季その場面で投げた救援（勝ちパターン中心）、'
                            'それ以外の場面はそれ以外で投げた救援。短期決戦: いつも接戦の終盤の救援陣')
    use_ml = st.toggle('打席結果の確率を機械学習で出す（オフ = log5）', value=False, key='sim_use_ml',
                       help='機械学習では、アウト・走者・ホーム/ビジターによっても確率が変わります。'
                            '2026年のポストシーズンの検証（2026-12-03）では、試合の得点・勝敗の当たり具合は log5 の方が良かったので既定はオフ')
    ca, ch = st.columns(2)
    with ca:
        away = _sim_team_inputs(sim, type_model, 'away', 'ビジター（先攻）', 4, auto_form)
    with ch:
        home = _sim_team_inputs(sim, type_model, 'home', 'ホーム（後攻）', 0, auto_form)

    n = st.select_slider('シミュレーション回数', [200, 500, 1000, 2000, 5000], value=1000, key='sim_n')
    if away['team'] == home['team']:
        st.warning('同じ球団同士になっています。')
    if st.button('▶ シミュレーション開始', type='primary', key='sim_run'):
        with st.spinner(f'{n} 試合をシミュレーション中...'):
            mlm = load_ml_model(type_model, len(type_model['runs']), CODE_VERSION) if use_ml else None
            bullpen = 'short' if bp_mode.startswith('短期') else 'season'
            st.session_state['sim_result'] = (game_sim.simulate_many(sim, away, home, n=n, seed=None, ml_model=mlm,
                                                                     bullpen=bullpen),
                                              away, home)

    if 'sim_result' not in st.session_state:
        return
    r, away, home = st.session_state['sim_result']
    a, h = away['team'], home['team']
    st.divider()
    st.subheader('📊 結果')
    m1, m2, m3 = st.columns(3)
    m1.metric(f'{a} の勝率', f"{r['勝率']['away']:.1%}")
    m2.metric(f'{h} の勝率', f"{r['勝率']['home']:.1%}")
    m3.metric('引き分け（12回）', f"{r['勝率']['引き分け']:.1%}")
    s1, s2 = st.columns(2)
    s1.metric(f'{a} の平均得点', f"{r['平均得点']['away']:.2f}")
    s2.metric(f'{h} の平均得点', f"{r['平均得点']['home']:.2f}")

    dist = pd.DataFrame({a: r['得点分布']['away'], h: r['得点分布']['home']}).fillna(0).sort_index()
    fig = go.Figure([go.Bar(name=a, x=dist.index, y=dist[a]), go.Bar(name=h, x=dist.index, y=dist[h])])
    fig.update_layout(barmode='group', title='得点の分布', xaxis_title='得点', yaxis_title='割合',
                      yaxis_tickformat='.0%', height=360, margin=dict(l=20, r=20, t=50, b=40))
    st.plotly_chart(fig, width='stretch')

    top = r['スコア'].reset_index()
    top.columns = [a, h, '確率']
    top['確率'] = top['確率'].map(lambda v: f'{v:.1%}')
    st.markdown('**よく出たスコア**')
    st.dataframe(top, width='stretch', hide_index=True)

    inn = pd.DataFrame({a: r['イニング平均']['away'], h: r['イニング平均']['home']},
                       index=[f'{i}回' for i in range(1, 10)]).T.round(2)
    st.markdown('**イニングごとの平均得点**')
    st.dataframe(inn, width='stretch')

    st.divider()
    st.subheader('📝 1試合の流れ（シミュレーションの1回分）')
    smp = r['サンプル']
    cols = [f'{i}' for i in range(1, max(len(smp['line']['away']), len(smp['line']['home'])) + 1)]
    ls = pd.DataFrame([smp['line']['away'] + [None] * (len(cols) - len(smp['line']['away'])),
                       smp['line']['home'] + [None] * (len(cols) - len(smp['line']['home']))],
                      index=[a, h], columns=cols)
    ls = ls.map(lambda v: 'X' if v is None or (isinstance(v, float) and np.isnan(v)) else int(v))
    ls['計'] = [smp['away'], smp['home']]
    st.dataframe(ls.astype(str), width='stretch')   # 「X」（9回裏なし）と数字が混ざるので文字列で表示
    log = pd.DataFrame(smp['log'])
    log['攻撃'] = np.where(log['表裏'] == '表', a, h)
    st.dataframe(log[['回', '表裏', '攻撃', '打順', '打者', '投手', 'アウト', '走者', '結果', '得点', 'スコア']],
                 width='stretch', height=420, hide_index=True)
    st.caption('※ 結果は「三振・凡退・四死球・単打・二塁打・三塁打・本塁打」の7種類。走者の進み方（併殺・進塁打・盗塁など）は'
               '2023〜2026年のプレーバイプレーで同じ状況・同じ結果のときに実際に起きたことから引いています（過去の年ほど軽く数える）。'
               '代打・守備交代・救援投手の個別の起用は入れていません。')


# ============================================================
# 条件別 wOBA ページ（core.build_pa_table / woba_stats / woba_breakdown）
# ============================================================
WOBA_GROUPS = {
    '相手の左右': None,          # 打者なら投手の腕、投手なら打者の打席
    '相手のタイプ': None,
    '対戦球団': None,
    '走者': '走者',
    '得点圏': '得点圏',
    'アウト': 'アウト',
    'イニング': 'イニング帯',
    'ホーム/ビジター': 'ホーム/ビジター',
    '区分（シーズン/ポストシーズン）': '区分',
}


def _fmt3(v):
    return f'{v:.3f}' if pd.notna(v) else '—'


# ============================================================
# 予測の検証ページ（2026-12-17）
#   validate.py --export-app で作った data/validation/*.csv.gz（テストの各打席に、各予測方法の予測を並べた表）を読み、
#   学習に使っていない試合で、どの予測方法がよく当たるかを比べる
# ============================================================
VALIDATION_DIR = os.path.join(BASE_DIR, 'data', 'validation')
VALIDATION_TESTS = {
    'preseason': '開幕前の予測（2023〜2025年だけで学習 → 2026年レギュラーシーズン全試合を予測）',
    'postseason': 'ポストシーズン（レギュラーシーズンで学習 → CS・日本シリーズを予測）',
    'season-tail': 'シーズン終盤（シーズン前半〜中盤の80%で学習 → 残り20%を予測）',
    'early-season': '開幕直後（最初の約10%で学習 → 残り90%を予測）',
}
VALIDATION_METHOD_NOTES = {
    'RE24のみ': 'アウト・走者の24場面ごとの平均得点だけ（基準。打者・投手を考えない「何もしない場合」の物差し）',
    '勾配ブースティング': '決定木を少しずつ足して誤差を減らすモデル（HistGradientBoosting。メインページの「期待得点」に使っているモデル）',
    '多項ロジスティック回帰': '特徴量の重み付き和から7種類の確率を出す、いちばん単純なモデル（特徴量は標準化）',
    'ランダムフォレスト': '打席を選び直して作った決定木 200 本の多数決の平均',
    'ニューラルネットワーク': '多層パーセプトロン（64→32 個のニューロン、特徴量は標準化、早期終了）',
}


@st.cache_data(show_spinner=False)
def load_validation(name: str, stamp: str) -> pd.DataFrame | None:
    """検証用の表。stamp（ファイルの大きさと更新時刻）をキャッシュのキーに入れ、表を作り直したら読み直す"""
    path = os.path.join(VALIDATION_DIR, f'{name}.csv.gz')
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, encoding='utf-8-sig', dtype={'game_id': str, '打者ID': str})


def _verdict(row, base: str = 'RE24のみ') -> str:
    """95%区間から、基準との差の判定"""
    if row['予測方法'] == base:
        return '基準'
    if row['95%区間 上限'] < 0:
        return '◎ 基準より良い'
    if row['95%区間 下限'] > 0:
        return '× 基準より悪い'
    return '△ 差ははっきりしない'


def page_validation():
    st.title('✅ 予測の検証')
    st.caption('学習に使っていない試合で、機械学習モデルの予測と実際の結果を比べます。'
               'どのモデルも同じ特徴量（打者・投手の結果の割合、クラスター、アウト・走者、左右など）で'
               '1打席の結果7種類の確率を学習し、期待得点 = RE24 ＋ Σ 確率 × 場面ごとの得点価値 とします。'
               '学習はテストより前の試合と 2023〜2025年の試合だけです。')
    avail = [k for k in VALIDATION_TESTS if os.path.exists(os.path.join(VALIDATION_DIR, f'{k}.csv.gz'))]
    if not avail:
        st.info('検証用の表がありません。手元で `python validate.py --export-app` を実行してください（README 参照）。')
        return
    test = st.radio('テスト', avail, format_func=VALIDATION_TESTS.get, key='val_test')
    vpath = os.path.join(VALIDATION_DIR, f'{test}.csv.gz')
    df = load_validation(test, f'{os.path.getsize(vpath)}-{os.path.getmtime(vpath)}-{CODE_VERSION}')
    methods = validation_methods(df)
    info_path = os.path.join(VALIDATION_DIR, 'info.csv')
    if os.path.exists(info_path):
        inf = pd.read_csv(info_path, encoding='utf-8-sig').set_index('テスト')
        if test in inf.index:
            r = inf.loc[test]
            st.caption(f"学習 {int(r['学習試合'])} 試合 → テスト {int(r['テスト試合'])} 試合・{int(r['テスト打席']):,} 打席"
                       f"（作成日 {r['作成日']}）")

    # モデル名のボタンは横幅が要るので1行使う（列に入れると見切れて隣と重なる）
    sel = st.pills('比べるモデル', methods, selection_mode='multi', default=methods, key=f'val_methods_{test}') or []
    c2, c3 = st.columns([3, 2])
    with c2:
        target = st.radio('何を当てるか', list(VALIDATION_TARGETS), format_func=VALIDATION_TARGETS.get, key='val_target')
    with c3:
        base = st.selectbox('比べる基準', methods, index=methods.index('RE24のみ') if 'RE24のみ' in methods else 0,
                            key=f'val_base_{test}',
                            help='「RE24のみ」で機械学習に意味があるか、モデルを選ぶとモデルどうしの差が偶然かどうかを確かめられる')
    with st.expander('モデルと指標の説明'):
        st.dataframe(pd.DataFrame({'モデル': list(VALIDATION_METHOD_NOTES), '内容': list(VALIDATION_METHOD_NOTES.values())}),
                     hide_index=True, width='stretch')
        st.markdown(
            '- **打席の得点価値（ΔRE）** = 打席後の場面の RE24 − 打席前の場面の RE24 ＋ その打席で入った得点。打者1人の打席の価値\n'
            '- **イニング終了までの得点（runs_after）** = その打席からイニングの終わりまでに入った得点（後の打者の分も含む）\n'
            '- **RMSE** = √(平均((実際 − 予測)²))。小さいほど良い。1打席の結果は偶然の影響が大きいので、どのモデルでも差は小さい\n'
            '- **基準との差** = RMSE − 基準（既定は「RE24のみ」）の RMSE。マイナスなら基準より良い。**95%区間**は試合を選び直して'
            '計算した範囲で、区間全体がマイナスなら「偶然ではなく良い」と言える\n'
            '- **平均誤差** = 平均(予測 − 実際)。プラスなら多めに予測している\n'
            '- **log loss** = −平均(log 実際に起きた結果の確率)。結果7種類の確率がどれだけ当たっているか。小さいほど良い')
    if not [m for m in sel if m != 'RE24のみ']:   # 「RE24のみ」だけでは比べるものがない
        st.warning('機械学習のモデルを1つ以上選んでください。')
        return
    shown = sel if base in sel else [base] + sel

    if test == 'preseason':
        st.info('2026年の試合を1つも使わずに予測しています（RE24 も 2023〜2025年から計算）。'
                '2026年は過去3年より得点が多い年だったので、どの方法も得点を少なめに予測します（平均誤差がマイナス）。'
                'なお、各打席の打者・投手の組み合わせ（誰が何打席出たか）は実際の 2026年のものを使い、'
                '選手の実力（打席の結果の確率）だけを予測しています。投手の球速・球種の割合（選手マスタ）は 2026年のものですが、'
                '使わずに学習しても結果はほぼ同じでした（勾配ブースティングの RE24 との差 −0.0012、チームの相関 0.94。2026-12-17）。')
    tab1, tab2, tab3, tab4, tab5 = st.tabs(['📋 精度の比較', '📈 予測と実際', '🔍 試合ごと', '👤 打者ごと', '🏟 チームごと'])
    with tab1:
        res = compare_methods(df, shown, target, base=base)
        res.insert(1, '判定', res.apply(lambda r: _verdict(r, base), axis=1))
        best = res[res['予測方法'] != 'RE24のみ'].iloc[0]
        diff_txt = ('比べる基準' if best['予測方法'] == base else f"「{base}」との差 {best['基準との差']:+.4f}")
        st.markdown(f"**誤差（RMSE）が最も小さかったのは「{best['予測方法']}」**（RMSE {best['RMSE']:.4f}、{diff_txt}）")
        if res['log loss'].notna().any():
            bl = res.loc[res['log loss'].idxmin()]
            st.markdown(f"**結果の確率（log loss）が最もよく当たったのは「{bl['予測方法']}」**（{bl['log loss']:.4f}）")
        st.dataframe(res, hide_index=True, width='stretch', column_config={
            'RMSE': st.column_config.NumberColumn(format='%.4f'),
            '基準との差': st.column_config.NumberColumn(format='%+.4f'),
            '95%区間 下限': st.column_config.NumberColumn(format='%+.4f'),
            '95%区間 上限': st.column_config.NumberColumn(format='%+.4f'),
            '基準より良い割合': st.column_config.NumberColumn(format='percent'),
            '平均誤差': st.column_config.NumberColumn(format='%+.4f'),
            'log loss': st.column_config.NumberColumn(format='%.4f')})
        rr = res[res['予測方法'] != base].sort_values('基準との差')
        fig = go.Figure(go.Bar(
            x=rr['基準との差'], y=rr['予測方法'], orientation='h',
            marker_color=['#2e7d32' if u < 0 else ('#c62828' if lo > 0 else '#9e9e9e')
                          for lo, u in zip(rr['95%区間 下限'], rr['95%区間 上限'])],
            error_x=dict(type='data', symmetric=False, array=rr['95%区間 上限'] - rr['基準との差'],
                         arrayminus=rr['基準との差'] - rr['95%区間 下限'])))
        fig.add_vline(x=0, line_dash='dash', line_color='gray')
        fig.update_layout(title=f'「{base}」との RMSE の差（左ほど良い。線は95%区間）', height=80 + 45 * len(rr),
                          xaxis_title='RMSE の差', yaxis=dict(autorange='reversed'), margin=dict(l=10, r=10, t=50, b=40))
        st.plotly_chart(fig, width='stretch')
        st.caption('緑 = 区間全体がマイナス（基準より良い）、赤 = 区間全体がプラス（基準より悪い）、灰色 = 差ははっきりしない。'
                   + ('テストが16試合と少ないので、区間が広くなります。' if test == 'postseason' else ''))

    with tab2:
        st.markdown('予測の小さい順に打席を10等分し、区間ごとに「予測の平均」と「実際の平均」を比べます。'
                    '点が斜めの線に乗っていれば、予測の大きさが当たっています。')
        cal_methods = st.multiselect('表示する予測方法', [m for m in shown if m != 'RE24のみ' or target == '得点'],
                                     default=[m for m in ('勾配ブースティング', '多項ロジスティック回帰') if m in shown], key='val_cal')
        fig = go.Figure()
        lo_hi = []
        for m in cal_methods:
            ct = calibration_table(df, m, target)
            lo_hi += [ct['予測の平均'].min(), ct['予測の平均'].max(), ct['実際の平均'].min(), ct['実際の平均'].max()]
            fig.add_trace(go.Scatter(x=ct['予測の平均'], y=ct['実際の平均'], mode='lines+markers', name=m,
                                     customdata=ct['打席'], hovertemplate='予測 %{x:.3f} / 実際 %{y:.3f}（%{customdata} 打席）'))
        if lo_hi:
            a, b = min(lo_hi), max(lo_hi)
            fig.add_trace(go.Scatter(x=[a, b], y=[a, b], mode='lines', name='予測 = 実際',
                                     line=dict(dash='dash', color='gray')))
        fig.update_layout(xaxis_title='予測の平均', yaxis_title='実際の平均', height=450, margin=dict(t=30))
        st.plotly_chart(fig, width='stretch')

    with tab3:
        games = (df.groupby('game_id').agg(日付=('日付', 'first'), ビジター=('ビジター', 'first'), ホーム=('ホーム', 'first'))
                 .sort_values(['日付', 'game_id']))
        gid = st.selectbox('試合', list(games.index), index=None, placeholder='試合を選んでください',
                           format_func=lambda g: f"{games.at[g, '日付']}　{games.at[g, 'ビジター']} - {games.at[g, 'ホーム']}",
                           key=f'val_game_{test}')
        if gid is None:
            st.info('試合を選ぶと、1打席ずつの予測と実際の結果を表示します。')
        else:
            g = df[df['game_id'] == gid]
            gr = compare_methods(g, shown, target, base=base, n_boot=1)[['予測方法', 'RMSE', '基準との差', '平均誤差']]
            st.markdown('**この試合での誤差**')
            st.dataframe(gr, hide_index=True, width='stretch', column_config={
                c: st.column_config.NumberColumn(format='%+.4f' if c != 'RMSE' else '%.4f') for c in ('RMSE', '基準との差', '平均誤差')})
            cols = ['イニング', 'アウト', 'ランナー', '打者', '投手', '結果', target] + [f'{m}|{target}' for m in shown]
            t = g[cols].rename(columns={target: f'実際（{target}）', **{f'{m}|{target}': m for m in shown}})
            st.dataframe(t, hide_index=True, width='stretch', height=420,
                         column_config={c: st.column_config.NumberColumn(format='%.3f')
                                        for c in [f'実際（{target}）'] + shown})

    with tab4:
        st.markdown('テストの打席の **打席の得点価値（ΔRE）の合計** を、打者ごとに実際と予測で比べます。'
                    '実際が予測より大きい打者は「予測以上に打った」打者です。')
        min_pa = st.slider('最低打席', 5, 200, 10 if test == 'postseason' else 50, key=f'val_minpa_{test}')
        pe = player_error_table(df, shown, min_pa)
        if pe.empty:
            st.info('条件に合う打者がいません。最低打席を下げてください。')
        else:
            cand_m = [m for m in shown if m != 'RE24のみ']
            m_main = st.selectbox('比べるモデル', cand_m,
                                  index=cand_m.index('勾配ブースティング') if '勾配ブースティング' in cand_m else 0,
                                  key='val_player_method')
            pe['実際 − 予測'] = pe['実際'] - pe[m_main]
            fig = px.scatter(pe, x=m_main, y='実際', hover_name='打者', hover_data={'打席': True},
                             labels={m_main: f'予測の合計（{m_main}）', '実際': '実際の合計'})
            a, b = float(min(pe[m_main].min(), pe['実際'].min())), float(max(pe[m_main].max(), pe['実際'].max()))
            fig.add_trace(go.Scatter(x=[a, b], y=[a, b], mode='lines', name='予測 = 実際', line=dict(dash='dash', color='gray')))
            fig.update_layout(height=450, margin=dict(t=30))
            st.plotly_chart(fig, width='stretch')
            corr = float(np.corrcoef(pe[m_main], pe['実際'])[0, 1]) if len(pe) > 2 else float('nan')
            st.caption(f'予測の合計と実際の合計の相関係数 {corr:.2f}（{len(pe)} 人）')
            st.dataframe(pe.drop(columns=['打者ID']).sort_values('実際 − 予測', ascending=False), hide_index=True,
                         width='stretch', height=400,
                         column_config={c: st.column_config.NumberColumn(format='%+.2f')
                                        for c in ['実際', '実際 − 予測'] + shown})
    with tab5:
        st.markdown('テストの打席の **打席の得点価値（ΔRE）の合計** を、攻撃したチームごとに実際と予測で比べます。'
                    'プラスほど「平均的な打者より得点を生んだ」チームです。')
        d5 = df.assign(攻撃チーム=np.where(df['イニング'].astype(str).str.contains('表'), df['ビジター'], df['ホーム']))
        g5 = d5.groupby('攻撃チーム')
        tt = g5.agg(打席=('ΔRE', 'size'), 実際=('ΔRE', 'sum'))
        for m in shown:
            tt[m] = g5[f'{m}|ΔRE'].sum()
        tt = tt.sort_values('実際', ascending=False).reset_index()
        cand_t = [m for m in shown if m != 'RE24のみ']
        if cand_t:
            m_t = st.selectbox('比べるモデル', cand_t,
                               index=cand_t.index('勾配ブースティング') if '勾配ブースティング' in cand_t else 0,
                               key='val_team_method')
            fig = go.Figure([go.Bar(name='実際', x=tt['攻撃チーム'], y=tt['実際'], marker_color='#0F4C5C'),
                             go.Bar(name=f'予測（{m_t}）', x=tt['攻撃チーム'], y=tt[m_t], marker_color='#D1495B')])
            fig.update_layout(barmode='group', height=420, yaxis_title='ΔRE の合計（点）', margin=dict(t=30))
            st.plotly_chart(fig, width='stretch')
            corr = float(np.corrcoef(tt[m_t], tt['実際'])[0, 1]) if len(tt) > 2 else float('nan')
            st.caption(f'予測と実際の相関係数 {corr:.2f}（{len(tt)} チーム）。'
                       '得点環境の違いで全体が上下にずれても、チームの順番が合っていれば予測は役に立つ')
        st.dataframe(tt, hide_index=True, width='stretch',
                     column_config={c: st.column_config.NumberColumn(format='%+.1f') for c in ['実際'] + shown})


def page_woba(type_model):
    st.title('📈 条件別 wOBA')
    if type_model is None or 'pa' not in type_model:
        st.error('打席データに打者ID・投手ID の列がないため計算できません。')
        return
    pa_all = type_model['pa'].copy()
    pa_all['得点圏'] = np.where(pa_all['走者'].isin(core_RISP), '得点圏', '得点圏以外')
    pa_all['イニング帯'] = pd.cut(pa_all['イニング番号'], [0, 3, 6, 9, 99],
                                 labels=['1〜3回', '4〜6回', '7〜9回', '延長']).astype(str)
    w = type_model.get('woba_weights')
    st.caption('一球速報の打席から wOBA を計算します。'
               'wOBA = (0.726×四球 + 0.735×死球 + 0.889×単打 + 1.360×二塁打 + 1.858×三塁打 + 2.164×本塁打)'
               ' ÷ (打席 − 敬遠 − 犠打)。係数は 2026年 NPB のデータから算出した値（下の「係数の算出」）。')

    role = st.radio('対象', ['打者', '投手'], horizontal=True, key='woba_role')
    me, opp = ('打者', '投手') if role == '打者' else ('投手', '打者')
    pa_all['相手の左右'] = pa_all['投手の腕' if role == '打者' else '打者の打席']
    pa_all['相手のタイプ'] = pa_all['投手タイプ' if role == '打者' else '打者タイプ']
    pa_all['対戦球団'] = pa_all['投手球団' if role == '打者' else '打者球団']
    pa_all['自球団'] = pa_all['打者球団' if role == '打者' else '投手球団']

    # 選択欄の打席数は、下の成績の既定（期間 = レギュラーシーズン全体）と同じ数え方にする
    pa_all['_reg'] = pa_all['区分'].eq('レギュラーシーズン')
    cnt = (pa_all.groupby(f'{me}ID').agg(名前=(f'{me}名', 'first'), 球団=('自球団', 'last'), 打席=('_reg', 'sum'))
           .sort_values('打席', ascending=False))
    q = st.text_input('🔍 選手名を入力', key='woba_query')
    cand = cnt[cnt['名前'].map(lambda x: name_matches(q, x))] if q else cnt
    if cand.empty:
        st.warning('一致する選手がいません。')
        return
    pid = st.selectbox('選手', list(cand.index), index=_first_index(list(cand.index), q, f'woba_player_{role}'),
                       placeholder='選手を選んでください',
                       format_func=lambda x: f"{cnt.loc[x, '名前']}（{cnt.loc[x, '球団']}／レギュラーシーズン {int(cnt.loc[x, '打席'])} 打席）",
                       key=f'woba_player_{role}')
    if pid is None:
        st.info('選手名を入力するか、一覧から選手を選んでください。')
        return

    st.markdown('**条件**')
    # 複数選択はボタン（pills）にする。狭い列の multiselect は選んだ項目が見切れるため（2026-12-03）
    def _pick(label, options, key, fmt=str):
        return st.pills(label, options, selection_mode='multi', default=options, format_func=fmt, key=key) or []
    c1, c2 = st.columns(2)
    with c1:
        period = st.selectbox('期間', ['レギュラーシーズン全体', 'シーズン前半', 'シーズン後半', '直近10試合',
                                      '直近30試合', 'ポストシーズン', '全試合'], key='woba_period')
    with c2:
        runner = st.selectbox('走者', ['すべて', '走者なし', '走者あり', '得点圏', '満塁'], key='woba_runner')
    # 3列に並べると、狭い画面でアウトのボタンがはみ出して隣の列と重なるので、2列＋1行にする
    c1, c2 = st.columns([1, 2])
    with c1:
        lr = _pick(f'{opp}の左右', ['右', '左'], 'woba_lr')
    with c2:
        outs = _pick('アウト', [0, 1, 2], 'woba_outs', fmt=lambda o: f'{o}アウト')
    hv = _pick('ホーム/ビジター', ['ホーム', 'ビジター'], 'woba_hv')
    types = sorted(pa_all['相手のタイプ'].dropna().unique())
    typ = _pick(f'{opp}のタイプ', types, f'woba_type_{role}')
    teams = sorted(pa_all['対戦球団'].dropna().unique())
    tms = _pick('対戦球団', teams, 'woba_teams')
    st.caption('ボタンを押すと、その条件を外す／戻す（全部選んだ状態 = 絞り込みなし）')
    empty = [lab for lab, sel in ((f'{opp}の左右', lr), ('アウト', outs), ('ホーム/ビジター', hv),
                                  (f'{opp}のタイプ', typ), ('対戦球団', tms)) if not sel]
    if empty:
        st.warning(f"{'・'.join(empty)} が1つも選ばれていないので、該当する打席がありません。")

    def _apply(df, player=None):
        if period == 'ポストシーズン':
            df = df[df['区分'] == 'ポストシーズン']
        elif period != '全試合':
            df = df[df['区分'] == 'レギュラーシーズン']
            # 前半・後半・直近は試合日の順（'順'）で決める。振替試合は試合ID の順と一致しないため
            mid = np.median(df['順'].unique())
            if period == 'シーズン前半':
                df = df[df['順'] <= mid]
            elif period == 'シーズン後半':
                df = df[df['順'] > mid]
            elif period.startswith('直近') and player is not None:
                n = int(period.replace('直近', '').replace('試合', ''))
                last = sorted(df['順'].unique())[-n:]
                df = df[df['順'].isin(last)]
        # 全部選ばれている条件では絞り込まない（左右・タイプが不明な打席も残す）
        for col, sel, full in (('相手の左右', lr, ['右', '左']), ('相手のタイプ', typ, types),
                               ('対戦球団', tms, teams), ('アウト', outs, [0, 1, 2]),
                               ('ホーム/ビジター', hv, ['ホーム', 'ビジター'])):
            if set(sel) != set(full):
                df = df[df[col].isin(sel)]
        if runner == '走者なし':
            df = df[df['走者'] == '走者なし']
        elif runner == '走者あり':
            df = df[df['走者'] != '走者なし']
        elif runner == '得点圏':
            df = df[df['得点圏'] == '得点圏']
        elif runner == '満塁':
            df = df[df['走者'] == '満塁']
        return df

    mine = _apply(pa_all[pa_all[f'{me}ID'] == pid], player=pid)
    league = _apply(pa_all) if not period.startswith('直近') else None
    s = woba_stats(mine)
    st.divider()
    name = cnt.loc[pid, '名前']
    st.subheader(f'{name} の wOBA' + ('（被 wOBA）' if role == '投手' else ''))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('wOBA', _fmt3(s['wOBA']))
    if league is not None and len(league):
        lw = woba_stats(league)['wOBA']
        m2.metric('同じ条件のリーグ平均', _fmt3(lw),
                  delta=f"{s['wOBA'] - lw:+.3f}" if pd.notna(s['wOBA']) else None,
                  delta_color='normal' if role == '打者' else 'inverse')
    m3.metric('打席', f"{s['打席']}")
    text_metric(m4, '打率 / 出塁率 / 長打率', f"{_fmt3(s['打率'])} / {_fmt3(s['出塁率'])} / {_fmt3(s['長打率'])}",
                key='woba_slash')
    if s['打席'] < 50:
        st.caption('※ 打席が少ないので、偶然の影響が大きい値です（50打席で wOBA の標準誤差は約 ±0.07）。')
    st.dataframe(pd.DataFrame([{k: v for k, v in s.items() if k not in ('打率', '出塁率', '長打率', 'wOBA')}]),
                 width='stretch', hide_index=True)

    st.markdown('**条件ごとの内訳**')
    by_label = st.selectbox('内訳の分け方', list(WOBA_GROUPS), key='woba_by')
    by = WOBA_GROUPS[by_label] or by_label
    bd = woba_breakdown(mine, by)
    if not bd.empty:
        show = bd[[by, '打席', '打率', '出塁率', '長打率', 'wOBA', '本塁打', '四球', '三振']].copy()
        for c in ('打率', '出塁率', '長打率', 'wOBA'):
            show[c] = show[c].map(_fmt3)
        st.dataframe(show, width='stretch', hide_index=True)

    with st.expander('wOBA の係数の算出（2026年 NPB）'):
        if w:
            st.caption('各結果の得点価値 = その結果の打席で、得点期待値（RE24）がどれだけ増えたか＋入った得点 の平均。'
                       f"凡退の得点価値 {w['out_value']:.3f} との差に wOBA スケール {w['scale']:.3f} を掛けて、"
                       f"リーグ平均 wOBA がリーグ出塁率 {w['league_obp']:.3f} と同じになるようにしている。")
            names_ = {'BB': '四球（敬遠除く）', 'HBP': '死球', 'S': '単打', 'D': '二塁打', 'T': '三塁打', 'HR': '本塁打'}
            from core import WOBA_W_MLB, WOBA_W
            st.dataframe(pd.DataFrame({'結果': list(names_.values()),
                                       '使用中（NPB 2026）': [WOBA_W[k] for k in names_],
                                       '今のデータで算出し直した値': [round(w['weights'][k], 3) for k in names_],
                                       'MLB（以前の値）': [WOBA_W_MLB[k] for k in names_]}),
                         width='stretch', hide_index=True)
            st.caption('アプリの wOBA は「使用中」の係数（core.WOBA_W）で固定している。データを取り直すと算出し直した値は少し動くが、'
                       '差は 0.01 未満で、wOBA への影響は 0.001 未満')
            lab = {'1B': '単打', '2B': '二塁打', '3B': '三塁打', 'HR': '本塁打', 'BB': '四球', 'IBB': '敬遠',
                   'HBP': '死球', 'SO': '三振', 'OUT': '凡打', 'SF': '犠飛', 'SAC': '犠打', 'ROE': '失策出塁',
                   'UNKNOWN': '判定不能'}
            t = w['table'].rename(index=lab).round(3)
            st.dataframe(t, width='stretch')


# ============================================================
def main():
    gh_cfg = get_github_cfg()

    # 起動時の初期ページを「メイン」に固定
    if 'current_page' not in st.session_state:
        st.session_state['current_page'] = '🔮 メイン（予測）'

    # ---- サイドバー: ナビゲーション ----
    with st.sidebar:
        st.markdown('## ⚾ NPB 得点期待値')
        st.divider()

        # データの更新は手元のスクリプト（scraper.py など）で行う（2026-12-03 に設定ページを削除）
        page_options = ['🔮 メイン（予測）', '🎮 試合シミュレーション', '📈 条件別 wOBA', '👥 選手成績', '✅ 予測の検証']
        try:
            default_idx = page_options.index(st.session_state['current_page'])
        except ValueError:
            default_idx = 0

        page = st.radio(
            'メニュー',
            page_options,
            index=default_idx,
            label_visibility='collapsed',
            key='sidebar_navigation',
        )
        st.session_state['current_page'] = page

        st.divider()
        st.caption('プレーバイプレー（2023〜2025年は NPB 公式、2026年は一球速報）で学習した機械学習で、'
                   '1打席の結果の確率を予測し、場面ごとの期待得点（RE24 ＋ 打席の得点価値）を推定します。')

    current = st.session_state['current_page']

    if current == '✅ 予測の検証':   # 検証用の表だけ読むので、モデルを作る前に表示する
        page_validation()
        return

    if gh_cfg:
        src = (gh_cfg['token'], gh_cfg['repo_name'], gh_cfg['branch'])
    else:
        # トークン未設定 → PC 内の data/ フォルダから読む
        src = (None, None, None)
        st.sidebar.info('ローカルデータで表示中（GitHub トークン未設定）')
    (re24, counts, df_woba, league_avg, n_games, n_pa, df_career, df_team_runs,
     df_team_batting_stats, df_situational_stats, type_model) = load_model(*src, code_version=CODE_VERSION)
    df_pitchers = load_pitchers(*src, code_version=CODE_VERSION)
    df_season   = load_season_batting(*src, code_version=CODE_VERSION)

    if current == '🎮 試合シミュレーション':
        page_simulation(type_model)
    elif current == '📈 条件別 wOBA':
        page_woba(type_model)
    elif current == '🔮 メイン（予測）':
        if n_games == 0:
            st.info('試合データがありません。手元で `python scraper.py` を実行して取得してください（README 参照）。')
            st.stop()
        page_main(re24, counts, df_woba, league_avg, n_games, n_pa, df_career, df_team_runs,
                  df_team_batting_stats, df_situational_stats, df_pitchers, df_season, type_model)
    else:
        # 選手成績ページは、試合データ（PBP）が未取得でも打者・投手の成績を閲覧できる
        page_players(df_woba, df_career, df_team_batting_stats, df_pitchers, df_season, type_model)


if __name__ == '__main__':
    main()
