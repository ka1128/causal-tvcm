"""
エリアテスト用の仮データを生成する（地区別 × 週次）。

シナリオ
- 架空の全国外食チェーン（generate_data.py と同じ会社・同じキャンペーン）
- 2023〜2025年は、これまでどおり全国一律でキャンペーンを実施
- 2026年の春フェアで「エリアテスト」を実施：3地区だけTVを止める（ホールドアウト）
  デジタル増額・店頭販促は、10地区すべてで通常どおり実施

出力
- data/geo_weekly_visits.csv   地区別の週次データ（縦長：1行＝1地区×1週）。分析に使う列と、正解列
  （true_effect_tv_if_aired：TVを止めなかった場合のTV効果。機会損失の計算用）
- data/geo_regions.csv         地区の一覧（店舗シェア、テストでTVを止めた地区か）
- figures/geo_check_01_regions.png   地区別の来店客数の推移
- figures/geo_check_02_test.png      2026年春フェア前後：TVあり地区とTVなし地区の比較

使い方（Jupyterのセルで）
    %run ../generate_geo_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import japanize_matplotlib  # noqa: F401
except ImportError:
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "Hiragino Sans", "DejaVu Sans"]

# ------------------------------------------------------------
# 0. 基本設定
# ------------------------------------------------------------
SEED = 2026
rng = np.random.default_rng(SEED)

try:
    BASE = Path(__file__).resolve().parent
except NameError:
    BASE = Path.cwd().parent
DATA_DIR = BASE / "data"
FIG_DIR = BASE / "figures"
DATA_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# 週次（月曜始まり）2023年1月〜2026年6月の183週
dates = pd.date_range("2023-01-02", periods=183, freq="W-MON")
n = len(dates)
doy = dates.dayofyear.values
t = np.arange(n)

BASE_VISITS = 1_500_000      # 全国合計の週あたり来店客数の基準値
TREND_PER_YEAR = 0.02
ALWAYS_ON_LIFT = 0.040       # 常時出稿のデジタルの効果

# ------------------------------------------------------------
# 1. 地区の設定
#    share：全国の来店客数に占める割合（店舗数の多さ）
#    tv_resp：TVの効きやすさ（1.0が全国平均。地区ごとに少し違う）
#    winter：冬の落ち込み（雪国ほど大きい）
#    holdout：2026年春フェアでTVを止める地区
# ------------------------------------------------------------
REGIONS = pd.DataFrame([
    # region,      share, tv_resp, winter, holdout
    ("関東",        0.34,  1.00,   0.00,   0),
    ("関西",        0.18,  1.05,   0.00,   0),
    ("中京",        0.10,  0.95,   0.01,   0),
    ("北部九州",    0.07,  1.05,   0.00,   1),
    ("札幌",        0.05,  0.90,   0.05,   0),
    ("仙台",        0.05,  1.00,   0.03,   0),
    ("広島",        0.05,  1.10,   0.00,   1),
    ("静岡",        0.05,  0.95,   0.00,   0),
    ("新潟",        0.05,  0.90,   0.04,   1),
    ("岡山・香川",  0.06,  1.00,   0.00,   0),
], columns=["region", "share", "tv_resp", "winter", "holdout"])
assert abs(REGIONS["share"].sum() - 1) < 1e-9


# ------------------------------------------------------------
# 2. 季節性（generate_data.py と同じ外食の来店パターン）
# ------------------------------------------------------------
def bump(day, center, width):
    d = np.minimum(np.abs(day - center), 365 - np.abs(day - center))
    return np.exp(-0.5 * (d / width) ** 2)


def dining_season(day):
    return (
        1.0
        + 0.07 * bump(day, 124, 8)    # GW
        + 0.06 * bump(day, 215, 25)   # 夏休み全体
        + 0.08 * bump(day, 226, 9)    # お盆
        + 0.12 * bump(day, 360, 8)    # 年末
        + 0.10 * bump(day, 3, 6)      # 年始
        + 0.03 * bump(day, 82, 10)    # 春休み
        - 0.07 * bump(day, 45, 16)    # 2月の谷
        - 0.06 * bump(day, 165, 14)   # 6月（梅雨）の谷
    )


season = dining_season(doy)
trend = (1 + TREND_PER_YEAR) ** (t / 52)

# 全国共通のショック（景気・天候など）：全地区に同じように効く
common = np.zeros(n)
for i in range(1, n):
    common[i] = 0.6 * common[i - 1] + rng.normal(0, 0.012)

# ------------------------------------------------------------
# 3. キャンペーン設定（2023〜2025年は全国一律、2026年は春フェアのみ）
# ------------------------------------------------------------
CAMPAIGNS = {
    # name: (開始月, 開始日, TV総GRP, 季節による効き方, 店頭販促の効果率)
    "春フェア": (4, 14, 500, 1.00, 0.0052),
    "夏フェア": (7, 24, 400, 0.22, 0.0020),
    "年末": (12, 1, 600, 0.70, 0.0045),
}
WEEKS = 3
GRP_SPLIT = [0.40, 0.35, 0.25]
DIGITAL_BASE_WEEKLY = 2_000_000     # 全国の常時出稿（週200万円）
DIGITAL_BOOST_WEEKLY = 5_000_000    # 全国のキャンペーン増額（週500万円）

schedule = [(y, name) for y in [2023, 2024, 2025] for name in CAMPAIGNS] + [(2026, "春フェア")]

campaign = np.array([""] * n, dtype=object)
camp_week = np.zeros(n, dtype=int)
grp_nat = np.zeros(n)               # 全国（ホールドアウトしない地区）のGRP
boost_flag = np.zeros(n)            # デジタル増額の有無
store_rate = np.zeros(n)
tv_mult = np.zeros(n)
is_test = np.zeros(n, dtype=bool)   # 2026年春フェア（エリアテスト）の週

for year, name in schedule:
    m, d, grp, mult, srate = CAMPAIGNS[name]
    start = pd.Timestamp(year, m, d)
    start = start - pd.Timedelta(days=start.weekday())
    i0 = dates.get_loc(start)
    for k in range(WEEKS):
        campaign[i0 + k] = name
        camp_week[i0 + k] = k + 1
        grp_nat[i0 + k] = grp * GRP_SPLIT[k]
        boost_flag[i0 + k] = 1
        store_rate[i0 + k] = srate
        is_test[i0 + k] = (year == 2026)
    tv_mult[i0: i0 + WEEKS + 4] = mult

TEST_START = dates[is_test][0]


def adstock(x, decay):
    out = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        out[i] = x[i] + (decay * out[i - 1] if i > 0 else 0)
    return out


# ------------------------------------------------------------
# 4. 地区ごとに来店客数を作る
# ------------------------------------------------------------
rows = []
for _, r in REGIONS.iterrows():
    # 地区のTVのGRP：2026年春フェアは、ホールドアウト地区だけ0
    grp = grp_nat.copy()
    if r["holdout"] == 1:
        grp[is_test] = 0

    # 地区ごとの季節の違い（雪国は冬に落ち込む）と、地区だけのショック
    winter_dip = 1 - r["winter"] * (bump(doy, 30, 25) + 0.6 * bump(doy, 350, 15))
    local = np.zeros(n)
    for i in range(1, n):
        local[i] = 0.5 * local[i - 1] + rng.normal(0, 0.003)
    # 店舗数が少ない地区ほど、週ごとのブレが大きい
    noise_sd = 0.008 * np.sqrt(0.10 / r["share"])
    noise = rng.normal(0, noise_sd, n)

    base = (BASE_VISITS * r["share"] * trend * season * winter_dip
            * (1 + common) * (1 + local) * (1 + noise))
    no_campaign = base * (1 + ALWAYS_ON_LIFT)

    tv_lift = 0.034 * r["tv_resp"] * tv_mult * (1 - np.exp(-adstock(grp, 0.5) / 250))
    dig_lift = 0.012 * np.where(tv_mult > 0, 0.5 + 0.5 * tv_mult, 0) * adstock(boost_flag, 0.3)
    store_lift = store_rate

    eff_tv = no_campaign * tv_lift
    # TVを止めなかった場合のTV効果（ホールドアウト地区の機会損失の計算用）
    tv_lift_if = 0.034 * r["tv_resp"] * tv_mult * (1 - np.exp(-adstock(grp_nat, 0.5) / 250))
    eff_tv_if = no_campaign * tv_lift_if
    eff_dig = no_campaign * dig_lift
    eff_store = no_campaign * store_lift
    visits = no_campaign + eff_tv + eff_dig + eff_store

    rows.append(pd.DataFrame({
        "date": dates,
        "region": r["region"],
        "holdout": r["holdout"],
        "campaign": campaign,
        "campaign_week": camp_week,
        # --- 分析に使う列 ---
        "visits": visits.round(0).astype(int),
        "tv_grp": grp.round(1),
        "digital_spend": (r["share"] * (DIGITAL_BASE_WEEKLY + DIGITAL_BOOST_WEEKLY * boost_flag)).round(0).astype(int),
        "store_promo": (store_rate > 0).astype(int),
        # --- 正解列（答え合わせ用） ---
        "true_visits_no_campaign": no_campaign.round(0).astype(int),
        "true_visits_no_tv": (visits - eff_tv).round(0).astype(int),
        "true_effect_tv": eff_tv.round(0).astype(int),
        "true_effect_digital": eff_dig.round(0).astype(int),
        "true_effect_store": eff_store.round(0).astype(int),
        "true_effect_tv_if_aired": eff_tv_if.round(0).astype(int),
    }))

geo = pd.concat(rows, ignore_index=True)
geo.to_csv(DATA_DIR / "geo_weekly_visits.csv", index=False, encoding="utf-8-sig")
REGIONS.to_csv(DATA_DIR / "geo_regions.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------
# 5. 確認用の要約
# ------------------------------------------------------------
print("■ 生成したデータ: data/geo_weekly_visits.csv")
print(f"  {geo['region'].nunique()}地区 × {n}週 ＝ {len(geo)}行（{dates[0].date()}〜{dates[-1].date()}）")
print(f"■ エリアテスト：2026年春フェア（{TEST_START.date()}の週から3週間）")
hold = REGIONS[REGIONS["holdout"] == 1]
print(f"  TVを止めた地区：{'・'.join(hold['region'])}（店舗シェア合計 {hold['share'].sum():.0%}）")
print("  デジタル増額・店頭販促は全10地区で実施")

window = (geo["date"] >= TEST_START) & (geo["date"] < TEST_START + pd.Timedelta(weeks=WEEKS + 4))
on = geo[window & (geo["holdout"] == 0)]
off = geo[window & (geo["holdout"] == 1)]
tv_true = on["true_effect_tv"].sum()
lost = off["true_effect_tv_if_aired"].sum()
print("■ 正解（評価期間：実施3週＋終了後4週）")
print(f"  TVあり7地区のTV効果：{tv_true/1e4:.1f}万人")
print(f"  TVなし3地区のTV効果：{off['true_effect_tv'].sum()/1e4:.1f}万人（TVを流していないので0）")
print(f"  参考：TVを止めなかった場合に3地区で得られたはずのTV効果（機会損失）：{lost / 1e4:.1f}万人")

# ------------------------------------------------------------
# 6. 確認用グラフ
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 4.5))
for _, r in REGIONS.iterrows():
    s = geo[geo["region"] == r["region"]].set_index("date")["visits"] / 1e4
    ax.plot(s.index, s, lw=1.2, ls="--" if r["holdout"] else "-",
            label=f"{r['region']}{'（TV停止）' if r['holdout'] else ''}")
ax.axvspan(TEST_START, TEST_START + pd.Timedelta(weeks=WEEKS) - pd.Timedelta(days=1), color="#e76f51", alpha=0.15, lw=0)
ax.set_ylabel("来店客数（万人／週）")
ax.set_title("地区別の来店客数（破線＝2026年春フェアでTVを止めた地区）")
ax.legend(ncol=5, fontsize=8, frameon=False, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG_DIR / "geo_check_01_regions.png", dpi=150)

agg = (geo.assign(group=np.where(geo["holdout"] == 1, "TVなし3地区", "TVあり7地区"))
       .groupby(["date", "group"])["visits"].sum().unstack())
pre = agg[(agg.index < TEST_START) & (agg.index >= TEST_START - pd.Timedelta(weeks=52))]
idx = agg / pre.mean() * 100
view = idx[(idx.index >= TEST_START - pd.Timedelta(weeks=20)) & (idx.index < TEST_START + pd.Timedelta(weeks=WEEKS + 6))]
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(view.index, view["TVあり7地区"], color="#264653", lw=2, marker="o", ms=3, label="TVあり7地区")
ax.plot(view.index, view["TVなし3地区"], color="#e9c46a", lw=2, marker="o", ms=3, label="TVなし3地区")
ax.axvspan(TEST_START, TEST_START + pd.Timedelta(weeks=WEEKS) - pd.Timedelta(days=1), color="#e76f51", alpha=0.15, lw=0, label="2026年春フェア")
ax.set_ylabel("指数（直近1年の平均＝100）")
ax.set_title("TVあり地区とTVなし地区の来店客数（規模をそろえて比較）")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG_DIR / "geo_check_02_test.png", dpi=150)
plt.show()
