"""EDA: KPI monitoring and cohort retention on the cleaned UCI dataset.

Data source: data/processed/uci_clean.parquet (UCI Online Retail II, cleaned).
The synthetic pipeline used during development is archived under
archive/synthetic_pipeline/ and is NOT used here.
All figures saved to outputs/figures. No raw data is written back.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import BoundaryNorm, ListedColormap

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
FIG = ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=0.9)

# ---------------------------------------------------------------- real data load
tx = pd.read_parquet("data/processed/uci_clean.parquet")
tx["invoice_ts"] = pd.to_datetime(tx["invoice_ts"])
tx["revenue"] = tx["quantity"] * tx["unit_price"]
tx["month"] = tx["invoice_ts"].dt.to_period("M").dt.to_timestamp()

assert len(tx) == 776_624, f"unexpected cleaned row count: {len(tx):,}"
assert tx["customer_id"].nunique() == 5_861, "unexpected cleaned customer count"

labels = pd.read_parquet("data/processed/churn_labels_active.parquet")
main_rate = float(labels["churn"].mean() * 100)
main_n = len(labels)

# ---------------------------------------------------------------- KPI monitoring
monthly = (
    tx.groupby("month")
    .agg(
        active_customers=("customer_id", "nunique"),
        orders=("invoice_no", "nunique"),
        revenue=("revenue", "sum"),
    )
    .reset_index()
)
baseline = monthly["revenue"].iloc[:3].mean()
monthly["revenue_index"] = (monthly["revenue"] / baseline * 100).round(1)
monthly["aov"] = monthly["revenue"] / monthly["orders"]
baseline_aov = monthly["aov"].iloc[:3].mean()
monthly["aov_index"] = (monthly["aov"] / baseline_aov * 100).round(1)

# 月末快照：只用该月及之前的交易计算 last_ts，避免未来信息泄漏
snapshots = []
for month in monthly["month"]:
    month_end = month + pd.offsets.MonthEnd(0)
    hist = tx.loc[tx["invoice_ts"] <= month_end]
    last_ts = hist.groupby("customer_id")["invoice_ts"].max()
    inactive = (month_end - last_ts).dt.days > 90
    snapshots.append(
        {"month": month, "inactive_90d_rate": round(float(inactive.mean() * 100), 1)}
    )

kpi = monthly.merge(pd.DataFrame(snapshots), on="month")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
panels = [
    ("active_customers", "Active customers", "customers"),
    ("orders", "Orders", "orders"),
    ("revenue_index", "Revenue index (first 3 months avg = 100)", "index"),
    ("aov_index", "Average order value (first 3 months avg = 100)", "index"),
]
for ax, (col, title, unit) in zip(axes.flat, panels):
    ax.plot(kpi["month"], kpi[col], marker="o", linewidth=1.8, color="#4C78A8")
    ax.set_title(title)
    ax.set_ylabel(unit)
    ax.grid(alpha=0.3)
    if col == "revenue_index":
        ax.axhline(100, linestyle="--", linewidth=1, color="gray")
    ax.tick_params(axis="x", rotation=30)
fig.suptitle("KPI monitoring — cleaned UCI Online Retail II", fontsize=13)
fig.tight_layout()
fig.savefig(FIG / "kpi_monitoring.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- cohort retention
tx = tx.dropna(subset=["customer_id"]).copy()
first_month = tx.groupby("customer_id")["invoice_ts"].min().dt.to_period("M").dt.to_timestamp()
tx["cohort_month"] = tx["customer_id"].map(first_month)
tx["cohort_index"] = (
    (tx["month"].dt.year - tx["cohort_month"].dt.year) * 12
    + (tx["month"].dt.month - tx["cohort_month"].dt.month)
)
tx = tx[tx["cohort_index"] >= 0]

cohort_sizes = tx.groupby("cohort_month")["customer_id"].nunique()
counts = (
    tx.groupby(["cohort_month", "cohort_index"])["customer_id"]
    .nunique()
    .unstack(fill_value=0)
)
retention = counts.div(cohort_sizes, axis=0) * 100

last_month = tx["month"].max()
for cohort in retention.index:
    max_index = (last_month.year - cohort.year) * 12 + (last_month.month - cohort.month)
    retention.loc[cohort, retention.columns > max_index] = np.nan

# 报告与图只展示前 6 个 cohort / 前 7 个月，标签统一 YYYY-MM
shown = retention.iloc[:6, :7].copy()
shown.index = [c.strftime("%Y-%m") for c in shown.index]

plot_ret = retention.iloc[:8, :13].copy()
bounds = [0, 10, 20, 30, 40, 50, 70, 101]
cmap = ListedColormap(sns.color_palette("Blues", len(bounds) - 1))
norm = BoundaryNorm(bounds, cmap.N)

fig, ax = plt.subplots(figsize=(11, 5))
sns.heatmap(
    plot_ret,
    cmap=cmap,
    norm=norm,
    annot=True,
    fmt=".0f",
    linewidths=0.5,
    cbar_kws={"label": "Retention %"},
    ax=ax,
)
ax.set_title("Cohort retention by first-purchase month (YYYY-MM, cleaned UCI)")
ax.set_xlabel("Months since first purchase")
ax.set_ylabel("Cohort month (YYYY-MM)")
ax.set_yticklabels([c.strftime("%Y-%m") for c in plot_ret.index], rotation=0)
fig.tight_layout()
fig.savefig(FIG / "cohort_heatmap.png", dpi=150)
plt.close(fig)

mean_curve = retention.mean(axis=0, skipna=True)
m1 = float(mean_curve.get(1, float("nan")))
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(mean_curve.index, mean_curve.values, marker="o", linewidth=2, color="#4C78A8")
ax.set_ylim(0, 105)
ax.set_xlabel("Months since first purchase")
ax.set_ylabel("Average retention %")
ax.set_title("Average retention curve across cohorts (cleaned UCI)")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "retention_curve.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- report
latest = kpi.iloc[-1]
start = kpi.iloc[0]
report = [
    "# EDA report — KPI monitoring and cohort retention (UCI Online Retail II)",
    "",
    "This EDA is on the cleaned UCI dataset; the synthetic pipeline used during development is archived under archive/synthetic_pipeline/",
    "",
    f"> 数据源：`data/processed/uci_clean.parquet`（UCI Online Retail II，清洗后 **{len(tx):,} 行 / {tx['customer_id'].nunique():,} 客户**）；口径与 `churn_label_audit.md` 一致。",
    "> 合成阶段的 EDA 报告与生成器已归档至 `archive/synthetic_pipeline/`，不用于本报告、看板或对外物料。",
    "> 营收一律以指数表达（**前 3 个月均值 = 100**），不披露精确金额；客户为 B2B 礼品批发商，非 C 端零售。",
    "",
    "## 1. KPI 监控",
    "",
    "| 指标 | 首月 | 最新月 | 变化 | 口径 |",
    "|---|---:|---:|---:|---|",
    f"| 活跃客户 | {start.active_customers:,} | {latest.active_customers:,} | {latest.active_customers - start.active_customers:+,} | 当月有交易的去重客户数 |",
    f"| 订单数 | {start.orders:,} | {latest.orders:,} | {latest.orders - start.orders:+,} | 当月去重发票号 |",
    f"| 收入指数 | {start.revenue_index:.1f} | {latest.revenue_index:.1f} | {latest.revenue_index - start.revenue_index:+.1f} | 前 3 个月均值 = 100 |",
    f"| 客单价指数 | {start.aov_index:.1f} | {latest.aov_index:.1f} | {latest.aov_index - start.aov_index:+.1f} | 客单价 / 前 3 月平均客单价 × 100 |",
    f"| 90 天未活跃率（月末快照） | {start.inactive_90d_rate:.1f}% | {latest.inactive_90d_rate:.1f}% | {latest.inactive_90d_rate - start.inactive_90d_rate:+.1f}pp | 月末快照：距该月及之前末单 > 90 天占比 |",
    f"| 90 天流失率（active cohort 主口径） | — | {main_rate:.2f}% | — | cutoff 2011-06-09，n={main_n:,}，`churn_labels_active.parquet` |",
    "",
    "收入指数基准期固定为 2009-12 至 2010-02 三个月均值（= 100）；最新月 2011-12 只覆盖到 12 月 9 日，是非完整月。",
    "",
    "![KPI 监控](figures/kpi_monitoring.png)",
    "",
    "## 2. Cohort 留存",
    "",
    "留存 = 该 cohort 在第 N 月有交易的客户数 / cohort 初始客户数。cohort 标签为 `YYYY-MM`；仅展示前 6 个 cohort、前 7 个月。",
    "",
    shown.round(1).to_markdown(),
    "",
    "![Cohort 热力图](figures/cohort_heatmap.png)",
    "",
    "![平均留存曲线](figures/retention_curve.png)",
    "",
    "## 3. What / So What / Now What",
    "",
    f"**What**：最新月（2011-12，非完整月）活跃客户 {latest.active_customers:,}，收入指数 {latest.revenue_index:.1f}（前 3 月均值 = 100）；active cohort 主口径 90 天流失率 {main_rate:.2f}%（n={main_n:,}），月末快照口径 {latest.inactive_90d_rate:.1f}%；跨 cohort 平均 M1 留存 {m1:.1f}%。",
    "",
    "**So What**：留存衰减集中在首购后的第 1 个月（平均约五分之一复购），干预窗口应前置；若等到 90 天后再触达，可挽回人群已明显缩小。9 月的低流失率是圣诞季回归造成的季节性假象，不能当作常态基线。",
    "",
    "**Now What**：把干预候选池优先限定为「首购后 30–60 天、尚未完全沉默」的客户，并在 ROI 模拟器中把触达时点作为可调参数。这是**假设**，需在模拟器里做敏感性分析、最终用本地随机实验验证；本步骤只是描述性 EDA，不做个体级 uplift 排序的结论。",
    "",
    "## 4. 限制",
    "",
    "- 数据为公开 UCI 数据集的批发交易，不是任何真实客户的内部数据；营收仅以指数表达。",
    "- 最新月为不完整月；长月龄 cohort 存在右删失，热力图按可得月份截断（留白）。",
    "- 本步骤为描述性分析，不做因果推断；uplift 与 ROI 结论见 `uplift_appendix.md` 与 `roi_report.md`。",
    "- 图表颜色不超过 7 级，轴标签与基准线已标注。",
]

(ROOT / "outputs" / "eda_report.md").write_text("\n".join(report), encoding="utf-8")

print("KPI latest month:", latest["month"].strftime("%Y-%m"))
print(f"  active customers: {latest.active_customers:,}")
print(f"  revenue index: {latest.revenue_index:.1f}")
print(f"  inactive 90d snapshot: {latest.inactive_90d_rate:.1f}%")
print(f"  main 90d churn (active cohort): {main_rate:.2f}% (n={main_n:,})")
print(f"  average M1 retention: {m1:.1f}%")
print("Figures written to", FIG)
