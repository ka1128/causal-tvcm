"""
架空の全国外食チェーン（ファミリーレストラン・約300店舗）の週次データを生成する。

目的
- 「全国一斉TVCM＋デジタル＋店頭販促」を毎年同じ時期に実施する、比較群のない状況を再現する
- 真の効果（正解）を記録しておき、CausalPyで推定した結果と答え合わせできるようにする

出力
- data/weekly_visits.csv      週次データ（2023年1月〜2026年1月）（分析に使う列と、正解列）
- data/campaign_master.csv    キャンペーンごとの期間・出稿量・費用・真の効果
- figures/check_01_visits.png 来店客数の推移とキャンペーン期間
- figures/check_02_effects.png 2025年キャンペーンの真の効果の内訳
- figures/check_03_controls.png コントロール系列3種と来店客数の比較

使い方（Jupyterのセルで）
    %run ../generate_data.py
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
SEED = 42
rng = np.random.default_rng(SEED)

try:
    BASE = Path(__file__).resolve().parent
except NameError:
    BASE = Path.cwd().parent
DATA_DIR = BASE / "data"
FIG_DIR = BASE / "figures"
DATA_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# 週次（月曜始まり）2023年1月〜2026年1月の161週
# 年末キャンペーンの残存効果まで見るため、2026年1月末まで作る
dates = pd.date_range("2023-01-02", periods=161, freq="W-MON")
n = len(dates)
doy = dates.dayofyear.values
t = np.arange(n)

BASE_VISITS = 1_500_000      # 週あたりの来店客数（全国合計）の基準値
TREND_PER_YEAR = 0.02        # 年2%の緩やかな成長
SPEND_PER_VISIT = 1_200      # 客単価（円）
MARGIN_RATE = 0.35           # 限界利益率（増分売上のうち利益として残る割合）


# ------------------------------------------------------------
# 1. 季節性（外食の来店パターン）
# ------------------------------------------------------------
def bump(day, center, width):
    """年をまたぐガウス型の山（centerは年間通算日、widthは日数）"""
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


def retail_season(day):
    """小売全体：外食とは山の位置が違う（新生活の3月、年末商戦が大きい、夏は弱い）"""
    return (
        1.0
        + 0.10 * bump(day, 80, 12)    # 3月 新生活
        + 0.02 * bump(day, 124, 8)    # GW（小さい）
        + 0.05 * bump(day, 190, 10)   # 7月 夏のセール
        - 0.04 * bump(day, 226, 14)   # お盆はむしろ落ちる
        + 0.18 * bump(day, 355, 10)   # 年末商戦
        - 0.05 * bump(day, 30, 14)    # 1月後半〜2月の谷
    )


season = dining_season(doy)
trend = (1 + TREND_PER_YEAR) ** (t / 52)

# 市場全体に共通するショック（天候・景気など）：AR(1)
common = np.zeros(n)
for i in range(1, n):
    common[i] = 0.6 * common[i - 1] + rng.normal(0, 0.012)

# ------------------------------------------------------------
# 2. キャンペーン設定（毎年同じ時期・同じ内容）
# ------------------------------------------------------------
CAMPAIGNS = {
    # name: (開始月, 開始日, TV総GRP, 季節による効き方, 店頭販促の効果率)
    "春フェア": (4, 14, 500, 1.00, 0.0052),
    "夏フェア": (7, 24, 400, 0.22, 0.0020),
    "年末": (12, 1, 600, 0.70, 0.0045),
}
WEEKS = 3                         # 各キャンペーン3週間
GRP_SPLIT = [0.40, 0.35, 0.25]    # 週ごとのGRP配分
TV_COST_PER_GRP = 100_000         # 1GRPあたり10万円（500GRPで5,000万円）
DIGITAL_BASE_WEEKLY = 2_000_000   # デジタルの常時出稿（週200万円）
DIGITAL_BOOST_WEEKLY = 5_000_000  # キャンペーン中の増額（週500万円×3週＝1,500万円）
STORE_COST = 5_000_000            # 店頭販促・クーポン施策費（1回500万円）

campaign = np.array([""] * n, dtype=object)
camp_week = np.zeros(n, dtype=int)       # キャンペーンの何週目か（0は対象外）
tv_grp = np.zeros(n)
digital_spend = np.full(n, float(DIGITAL_BASE_WEEKLY))
store_flag = np.zeros(n, dtype=int)
tv_mult = np.zeros(n)                    # その時期のTVの効き方
store_rate = np.zeros(n)

master_rows = []
for year in [2023, 2024, 2025]:
    for name, (m, d, grp, mult, srate) in CAMPAIGNS.items():
        start = pd.Timestamp(year, m, d)
        start = start - pd.Timedelta(days=start.weekday())  # その週の月曜にそろえる
        idx0 = dates.get_loc(start)
        for k in range(WEEKS):
            i = idx0 + k
            campaign[i] = name
            camp_week[i] = k + 1
            tv_grp[i] = grp * GRP_SPLIT[k]
            digital_spend[i] += DIGITAL_BOOST_WEEKLY
            store_flag[i] = 1
            store_rate[i] = srate
        # 残存効果の期間もTVの効き方を引き継ぐ
        tv_mult[idx0: idx0 + WEEKS + 4] = mult
        master_rows.append(
            dict(
                year=year,
                campaign=name,
                start=dates[idx0].date(),
                end=(dates[idx0 + WEEKS - 1] + pd.Timedelta(days=6)).date(),
                tv_grp=grp,
                tv_cost=grp * TV_COST_PER_GRP,
                digital_boost_cost=DIGITAL_BOOST_WEEKLY * WEEKS,
                store_cost=STORE_COST,
            )
        )


# ------------------------------------------------------------
# 3. 真の効果（ベースに対する上乗せ率）
# ------------------------------------------------------------
def adstock(x, decay):
    out = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        out[i] = x[i] + (decay * out[i - 1] if i > 0 else 0)
    return out


# TV：残存効果（週50%持ち越し）＋飽和
tv_ad = adstock(tv_grp, 0.5)
tv_lift = 0.034 * tv_mult * (1 - np.exp(-tv_ad / 250))

# デジタル（増額分）：残存は短め（週30%）、効き方はTVと同じく時期の影響を受ける
boost = digital_spend - DIGITAL_BASE_WEEKLY
dig_ad = adstock(boost / DIGITAL_BOOST_WEEKLY, 0.3)
dig_lift = 0.012 * np.where(tv_mult > 0, 0.5 + 0.5 * tv_mult, 0) * dig_ad

# 店頭販促・クーポン：実施週のみ
store_lift = store_rate * store_flag

# 常時出稿のデジタル（毎週一定、キャンペーンとは別）
ALWAYS_ON_LIFT = 0.040

# ------------------------------------------------------------
# 4. 来店客数の生成
# ------------------------------------------------------------
noise = rng.normal(0, 0.010, n)
base = BASE_VISITS * trend * season * (1 + common) * (1 + noise)
visits_no_campaign = base * (1 + ALWAYS_ON_LIFT)

effect_tv = visits_no_campaign * tv_lift
effect_digital = visits_no_campaign * dig_lift
effect_store = visits_no_campaign * store_lift
effect_total = effect_tv + effect_digital + effect_store
visits = visits_no_campaign + effect_total

# ------------------------------------------------------------
# 5. コントロール系列（3パターン）
# ------------------------------------------------------------
# ① 外食市場全体の指数：季節性・共通ショックは同じ、キャンペーンの影響なし
market_index = (
    100 * (1.012 ** (t / 52)) * season * (1 + 0.9 * common)
    * (1 + rng.normal(0, 0.008, n))
)

# ② 近隣の競合チェーン：季節性は同じだが、自社キャンペーン中に客を奪われる
competitor_base = 800_000 * (1.01 ** (t / 52)) * season * (1 + common) * (1 + rng.normal(0, 0.012, n))
competitor_visits = competitor_base - 0.35 * effect_total

# ③ 小売全体の販売額指数：景気の動きは共有するが、季節の山が違う
retail_index = (
    100 * (1.015 ** (t / 52)) * retail_season(doy) * (1 + 0.7 * common)
    * (1 + rng.normal(0, 0.010, n))
)

# ------------------------------------------------------------
# 6. 保存
# ------------------------------------------------------------
df = pd.DataFrame(
    {
        "date": dates,
        "year": dates.year,
        "campaign": campaign,
        "campaign_week": camp_week,
        # --- 分析に使う列（実務で手に入るデータ） ---
        "visits": visits.round(0).astype(int),
        "tv_grp": tv_grp.round(1),
        "digital_spend": digital_spend.astype(int),
        "store_promo": store_flag,
        "market_index": market_index.round(2),
        "competitor_visits": competitor_visits.round(0).astype(int),
        "retail_index": retail_index.round(2),
        # --- 正解列（実務では手に入らない。答え合わせ用） ---
        "true_visits_no_campaign": visits_no_campaign.round(0).astype(int),
        "true_effect_total": effect_total.round(0).astype(int),
        "true_effect_tv": effect_tv.round(0).astype(int),
        "true_effect_digital": effect_digital.round(0).astype(int),
        "true_effect_store": effect_store.round(0).astype(int),
    }
)
df.to_csv(DATA_DIR / "weekly_visits.csv", index=False, encoding="utf-8-sig")

# キャンペーンごとの真の効果（実施3週＋残存4週の合計）
master = pd.DataFrame(master_rows)
rows = []
for _, r in master.iterrows():
    s = pd.Timestamp(r["start"])
    win = (df["date"] >= s) & (df["date"] < s + pd.Timedelta(weeks=WEEKS + 4))
    w = df.loc[win]
    inc = w["true_effect_total"].sum()
    cost = r["tv_cost"] + r["digital_boost_cost"] + r["store_cost"]
    rows.append(
        dict(
            true_incremental_visits=int(inc),
            true_tv_visits=int(w["true_effect_tv"].sum()),
            true_digital_visits=int(w["true_effect_digital"].sum()),
            true_store_visits=int(w["true_effect_store"].sum()),
            true_lift_pct=round(100 * inc / w["true_visits_no_campaign"].iloc[:WEEKS + 1].sum(), 2),
            total_cost=int(cost),
            true_incremental_revenue=int(inc * SPEND_PER_VISIT),
            true_roi=round(inc * SPEND_PER_VISIT * MARGIN_RATE / cost, 2),
        )
    )
master = pd.concat([master, pd.DataFrame(rows)], axis=1)
master.to_csv(DATA_DIR / "campaign_master.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------
# 7. 確認用の要約
# ------------------------------------------------------------
print("■ 生成したデータ: data/weekly_visits.csv", f"（{len(df)}週：{df.date.min().date()}〜{df.date.max().date()}）")
print()
print("■ 2025年キャンペーンの真の効果（実施3週＋残存4週）")
show = master[master["year"] == 2025][
    ["campaign", "start", "tv_grp", "true_incremental_visits", "true_lift_pct",
     "total_cost", "true_incremental_revenue", "true_roi"]
]
print(show.to_string(index=False))
print()
annual = df[df["year"] == 2025]
ad_share = (annual["true_effect_total"].sum() + (annual["true_visits_no_campaign"]
            * ALWAYS_ON_LIFT / (1 + ALWAYS_ON_LIFT)).sum()) / annual["visits"].sum()
print(f"■ 2025年の来店に占める広告全体の寄与（常時出稿含む）: {ad_share:.1%}")
mask = df["campaign"] == ""
print("■ キャンペーン期間外での来店客数との相関（コントロール系列の質の目安）")
for c in ["market_index", "competitor_visits", "retail_index"]:
    print(f"   {c:18s} r = {np.corrcoef(df.loc[mask, 'visits'], df.loc[mask, c])[0, 1]:.3f}")

# ------------------------------------------------------------
# 8. 確認用グラフ
# ------------------------------------------------------------
COL = {"春フェア": "#2a9d8f", "夏フェア": "#e9c46a", "年末": "#e76f51"}

# 図1：来店客数とキャンペーン期間
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(df["date"], df["visits"] / 1e4, color="#264653", lw=1.6, label="来店客数（実績）")
ax.plot(df["date"], df["true_visits_no_campaign"] / 1e4, color="#8d99ae", lw=1.2,
        ls="--", label="キャンペーンがなかった場合（真値）")
for _, r in master.iterrows():
    ax.axvspan(pd.Timestamp(r["start"]), pd.Timestamp(r["end"]),
               color=COL[r["campaign"]], alpha=0.25, lw=0)
for name, c in COL.items():
    ax.fill_between([], [], color=c, alpha=0.4, label=name)
ax.set_ylabel("来店客数（万人／週）")
ax.set_title("来店客数の推移とキャンペーン期間（毎年同じ時期に実施）")
ax.legend(loc="upper left", ncol=5, fontsize=9, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG_DIR / "check_01_visits.png", dpi=150)

# 図2：2025年の真の効果の内訳
d25 = df[(df["date"] >= "2025-03-24") & (df["date"] <= "2025-12-31")]
fig, ax = plt.subplots(figsize=(12, 4))
x = d25["date"]
ax.bar(x, d25["true_effect_tv"] / 1e4, width=5, color="#264653", label="TV")
ax.bar(x, d25["true_effect_digital"] / 1e4, width=5, bottom=d25["true_effect_tv"] / 1e4,
       color="#2a9d8f", label="デジタル（増額分）")
ax.bar(x, d25["true_effect_store"] / 1e4, width=5,
       bottom=(d25["true_effect_tv"] + d25["true_effect_digital"]) / 1e4,
       color="#e9c46a", label="店頭販促・クーポン")
ax.set_ylabel("増分来店客数（万人／週）")
ax.set_title("2025年キャンペーンの真の効果の内訳（実務では分からない部分）")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG_DIR / "check_02_effects.png", dpi=150)

# 図3：コントロール系列（期間外の平均で正規化して重ねる）
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
norm = lambda s: s / s[mask].mean() * 100
labels = {
    "market_index": "① 外食市場全体（良い系列）",
    "competitor_visits": "② 近隣の競合チェーン（キャンペーンの影響を受ける）",
    "retail_index": "③ 小売全体（季節の山が違う）",
}
for ax, (c, lab) in zip(axes, labels.items()):
    ax.plot(df["date"], norm(df["visits"]), color="#264653", lw=1.4, label="自社の来店客数")
    ax.plot(df["date"], norm(df[c]), color="#e76f51", lw=1.2, label=lab)
    for _, r in master.iterrows():
        ax.axvspan(pd.Timestamp(r["start"]), pd.Timestamp(r["end"]),
                   color=COL[r["campaign"]], alpha=0.2, lw=0)
    ax.legend(loc="upper left", fontsize=9, frameon=False, ncol=2)
    ax.set_ylabel("指数")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_title("コントロール系列3種と自社の来店客数（キャンペーン期間外の平均＝100）")
fig.tight_layout()
fig.savefig(FIG_DIR / "check_03_controls.png", dpi=150)
plt.show()
