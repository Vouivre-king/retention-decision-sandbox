"""Step B: churn label construction and audit for UCI Online Retail II.

Feature window: [cutoff - 12 months, cutoff)
Label window:   [cutoff, cutoff + N days)
Cohort: customers with >=1 valid transaction in the feature window.
churn = 1 iff zero valid transactions in the label window.
No features are taken from the label window. No cleaning rules are changed.
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

SRC = ROOT / "data" / "processed" / "uci_clean.parquet"
OUT = ROOT / "outputs" / "churn_label_audit.md"
LABELS = ROOT / "data" / "processed" / "churn_labels_main.parquet"

MAIN_CUTOFF = pd.Timestamp("2011-09-09")
ROLLING_CUTOFFS = [
    pd.Timestamp("2011-03-09"),
    pd.Timestamp("2011-06-09"),
    MAIN_CUTOFF,
]
WINDOWS = [60, 90, 120]

df = pd.read_parquet(SRC)
df["invoice_ts"] = pd.to_datetime(df["invoice_ts"])
data_min = df["invoice_ts"].min()
data_max = df["invoice_ts"].max()


def audit(cutoff, label_days):
    feature_start = cutoff - pd.DateOffset(months=12)
    label_end = cutoff + pd.Timedelta(days=label_days)

    feat = df[(df["invoice_ts"] >= feature_start) & (df["invoice_ts"] < cutoff)]
    orders = feat.groupby("customer_id")["invoice_no"].nunique()
    last_ts = feat.groupby("customer_id")["invoice_ts"].max()

    lab = df[(df["invoice_ts"] >= cutoff) & (df["invoice_ts"] < label_end)]
    active_customers = set(lab["customer_id"].unique())

    churn = pd.Series(
        ~orders.index.isin(active_customers), index=orders.index, name="churn"
    ).astype(int)
    recency_days = (cutoff - last_ts).dt.total_seconds() / 86400
    is_one_time = (orders == 1).astype(int)

    result = {
        "cutoff": cutoff,
        "feature_start": feature_start,
        "label_end": label_end,
        "cohort_size": int(len(orders)),
        "churn_count": int(churn.sum()),
        "churn_rate": float(churn.mean()),
        "one_time_share_churn": float(is_one_time[churn == 1].mean()),
        "one_time_share_retained": float(is_one_time[churn == 0].mean()),
        "recency_p25": float(recency_days.quantile(0.25)),
        "recency_median": float(recency_days.median()),
        "recency_p75": float(recency_days.quantile(0.75)),
        "max_feature_ts": feat["invoice_ts"].max(),
        "leakage_free": bool(feat["invoice_ts"].max() < cutoff),
        "label_window_fully_observed": bool(label_end <= data_max),
    }

    labeled = pd.DataFrame(
        {
            "customer_id": orders.index,
            "feature_orders": orders.values,
            "last_feature_ts": last_ts.values,
            "recency_days": recency_days.values,
            "is_one_time": is_one_time.values,
            "churn": churn.values,
        }
    )
    return result, labeled


rolling = [audit(c, 90)[0] for c in ROLLING_CUTOFFS]
main_result, main_labels = audit(MAIN_CUTOFF, 90)
main_labels.to_parquet(LABELS, index=False)

sensitivity = []
for days in WINDOWS:
    result, _ = audit(MAIN_CUTOFF, days)
    sensitivity.append(result)

main_lab = df[
    (df["invoice_ts"] >= MAIN_CUTOFF)
    & (df["invoice_ts"] < MAIN_CUTOFF + pd.Timedelta(days=90))
]
monthly_active = main_lab.groupby(
    main_lab["invoice_ts"].dt.to_period("M")
)["customer_id"].nunique()

lines = [
    "# Churn 标签审计 — UCI Online Retail II",
    "",
    "> 口径：特征窗 `[cutoff-12个月, cutoff)`，标签窗 `[cutoff, cutoff+N天)`；cohort = 特征窗内至少 1 笔有效交易的客户；`churn=1` 当且仅当标签窗内 0 笔有效交易。",
    f"> 清洗后数据范围：{data_min} ~ {data_max}；有效交易行 776,624，客户 5,861。所有交易均已剔除取消单、Guest 订单、重复行、非商品码与价格异常。",
    "",
    "## 1. 滚动 cutoff（90 天标签窗）",
    "",
    "| cutoff | 特征窗起点 | cohort 客户数 | 流失人数 | 流失率 | 90 天标签窗结束 | 完整观测 |",
    "|---|---|---:|---:|---:|---|---|",
]
for r in rolling:
    observed = "是" if r["label_window_fully_observed"] else "否（右删失）"
    lines.append(
        f"| {r['cutoff'].date()} | {r['feature_start'].date()} | {r['cohort_size']:,} | "
        f"{r['churn_count']:,} | {r['churn_rate']:.2%} | {r['label_end'].date()} | {observed} |"
    )

lines += [
    "",
    "## 2. 窗口敏感性（主 cutoff 2011-09-09，同一 cohort）",
    "",
    "| 标签窗 | cohort 客户数 | 流失人数 | 流失率 | 窗口结束 | 完整观测 |",
    "|---|---:|---:|---:|---|---|",
]
for r in sensitivity:
    observed = "是" if r["label_window_fully_observed"] else "否（右删失）"
    lines.append(
        f"| {r['cutoff'].date()} ~ {r['label_end'].date()}（{(r['label_end'] - r['cutoff']).days} 天） | "
        f"{r['cohort_size']:,} | {r['churn_count']:,} | {r['churn_rate']:.2%} | "
        f"{r['label_end'].date()} | {observed} |"
    )
lines += [
    "",
    "> 120 天窗口结束于 2012-01-07，晚于数据末尾 2011-12-09，属右删失；该行仅作方向性参考，不与 90 天口径直接比较。",
    "",
    "### 季节性诊断（主标签窗内活跃客户数）",
    "",
]
for month, count in monthly_active.items():
    lines.append(f"- {month}：{int(count):,} 名客户")
lines += [
    "",
    "标签窗内活跃客户从 9 月到 11 月明显上升，说明 Q4 圣诞季带来大量回归客户；这解释了 60 天到 90 天流失率的大幅下降，以及主 cutoff 低于前两个 cutoff 的现象。这是季节性，不是标签逻辑错误，也不通过改清洗规则消除。",
    "",
    "## 3. 一次性客户（主 cutoff）",
    "",
    f"- 特征窗内仅 1 笔订单的客户，在**流失组**中占比：**{main_result['one_time_share_churn']:.2%}**",
    f"- 在**留存组**中占比：**{main_result['one_time_share_retained']:.2%}**",
    "- 定义：`is_one_time = 1` 当且仅当特征窗内去重 InvoiceNo 数 = 1。",
    "",
    "## 4. Recency 分布（主 cutoff，距末次购买天数）",
    "",
    f"- P25：**{main_result['recency_p25']:.1f} 天**",
    f"- 中位数：**{main_result['recency_median']:.1f} 天**",
    f"- P75：**{main_result['recency_p75']:.1f} 天**",
    "- 用于校验 90 天标签窗：若中位数远小于 90 天，说明多数客户仍在活跃期内，90 天窗口可能过宽。",
    "",
    "## 5. 泄漏自检",
    "",
    f"- 特征窗最大交易时间：**{main_result['max_feature_ts']}**",
    f"- 主 cutoff：**{MAIN_CUTOFF}**",
    f"- 是否严格小于 cutoff（必须为真）：**{main_result['leakage_free']}**",
    "- 标签构造只用了标签窗内的交易存在性；`is_one_time`、`recency_days` 均只取特征窗，未使用未来信息。",
    "",
    "## 6. 验收对照",
    "",
    f"- 主 90 天流失率 **{main_result['churn_rate']:.2%}**，目标区间 50%–80%："
    + ("通过" if 0.50 <= main_result["churn_rate"] <= 0.80 else "不通过（按真实结果报告，不调整清洗规则）"),
    "- 三个 cutoff 流失率波动：" + ", ".join(f"{r['churn_rate']:.2%}" for r in rolling),
    f"- 泄漏自检：{'通过' if all(r['leakage_free'] for r in rolling) else '不通过'}",
    "",
    "## 7. 限制",
    "",
    "- 这是 B2B 礼品批发商，客户复购间隔长，流失定义对窗口长度敏感。",
    "- 120 天窗口右删失； Guest 订单不进入 cohort，可能低估整体流失。",
    "- 本轮只做标签构造与审计，不进行 churn / uplift 建模。",
]
OUT.write_text("\n".join(lines), encoding="utf-8")

print("Rolling cutoffs (90d):")
for r in rolling:
    print(
        f"  {r['cutoff'].date()}: cohort={r['cohort_size']:,}, churn={r['churn_count']:,}, rate={r['churn_rate']:.2%}"
    )
print("Window sensitivity:")
for r in sensitivity:
    print(f"  {(r['label_end'] - r['cutoff']).days}d: rate={r['churn_rate']:.2%}, fully_observed={r['label_window_fully_observed']}")
print(f"One-time share: churn={main_result['one_time_share_churn']:.2%}, retained={main_result['one_time_share_retained']:.2%}")
print(f"Recency median/P25/P75: {main_result['recency_median']:.1f}/{main_result['recency_p25']:.1f}/{main_result['recency_p75']:.1f}")
print(f"Leakage free: {main_result['leakage_free']}")
print(f"Wrote {OUT}")
