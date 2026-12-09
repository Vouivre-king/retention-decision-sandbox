"""Churn label construction and audit for UCI Online Retail II.

Two parallel cohorts:
  full   = >=1 valid transaction in [cutoff-12 months, cutoff)
  active = >=1 valid transaction in [cutoff-180 days, cutoff)

Feature values (orders, recency, is_one_time) always come from the 12-month
feature window. churn = 1 iff zero valid transactions in [cutoff, cutoff+N days).
No cleaning rules are changed. No modelling is performed here.
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

SRC = ROOT / "data" / "processed" / "uci_clean.parquet"
OUT = ROOT / "outputs" / "churn_label_audit.md"
LABELS_FULL = ROOT / "data" / "processed" / "churn_labels_full.parquet"
LABELS_ACTIVE = ROOT / "data" / "processed" / "churn_labels_active.parquet"
LABELS_MAIN = ROOT / "data" / "processed" / "churn_labels_main.parquet"

VALIDATION_CUTOFF = pd.Timestamp("2011-03-09")
MAIN_CUTOFF = pd.Timestamp("2011-06-09")
EXTRAPOLATION_CUTOFF = pd.Timestamp("2011-09-09")
CUTOFFS = [VALIDATION_CUTOFF, MAIN_CUTOFF, EXTRAPOLATION_CUTOFF]
CUTOFF_ROLES = {
    VALIDATION_CUTOFF: "同期验证",
    MAIN_CUTOFF: "主建模口径",
    EXTRAPOLATION_CUTOFF: "含圣诞季外推验证",
}
COHORT_TYPES = ["full", "active"]
ACTIVE_LOOKBACK = pd.Timedelta(days=180)
WINDOWS = [60, 90, 120]

df = pd.read_parquet(SRC)
df["invoice_ts"] = pd.to_datetime(df["invoice_ts"])
data_rows = len(df)
data_customers = int(df["customer_id"].nunique())
data_min = df["invoice_ts"].min()
data_max = df["invoice_ts"].max()


def audit(cutoff, label_days, cohort_type):
    feature_start = cutoff - pd.DateOffset(months=12)
    label_end = cutoff + pd.Timedelta(days=label_days)

    feat = df[(df["invoice_ts"] >= feature_start) & (df["invoice_ts"] < cutoff)]
    orders_all = feat.groupby("customer_id")["invoice_no"].nunique()
    last_all = feat.groupby("customer_id")["invoice_ts"].max()

    if cohort_type == "active":
        keep = last_all[last_all >= cutoff - ACTIVE_LOOKBACK].index
        orders = orders_all.loc[keep]
        last_ts = last_all.loc[keep]
    else:
        orders = orders_all
        last_ts = last_all

    lab = df[(df["invoice_ts"] >= cutoff) & (df["invoice_ts"] < label_end)]
    active_customers = set(lab["customer_id"].unique())

    churn = pd.Series(
        ~orders.index.isin(active_customers), index=orders.index, name="churn"
    ).astype(int)
    recency_days = (cutoff - last_ts).dt.total_seconds() / 86400
    is_one_time = (orders == 1).astype(int)

    result = {
        "cutoff": cutoff,
        "cohort_type": cohort_type,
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
        "window_constraint_holds": bool(feat["invoice_ts"].max() < cutoff),
        "label_window_fully_observed": bool(label_end <= data_max),
    }

    labeled = pd.DataFrame(
        {
            "customer_id": orders.index,
            "cohort_type": cohort_type,
            "cutoff": cutoff,
            "label_days": label_days,
            "feature_orders": orders.values,
            "last_feature_ts": last_ts.values,
            "recency_days": recency_days.values,
            "is_one_time": is_one_time.values,
            "churn": churn.values,
        }
    )
    return result, labeled


results = {}
labels = {}
for ctype in COHORT_TYPES:
    for cutoff in CUTOFFS:
        for days in WINDOWS:
            result, labeled = audit(cutoff, days, ctype)
            results[(ctype, cutoff, days)] = result
            if days == 90:
                labels[(ctype, cutoff)] = labeled

labels[("full", MAIN_CUTOFF)].to_parquet(LABELS_FULL, index=False)
labels[("active", MAIN_CUTOFF)].to_parquet(LABELS_ACTIVE, index=False)
labels[("full", MAIN_CUTOFF)].to_parquet(LABELS_MAIN, index=False)

rates_90 = {
    ctype: [results[(ctype, c, 90)]["churn_rate"] for c in CUTOFFS]
    for ctype in COHORT_TYPES
}
all_rates = [r for values in rates_90.values() for r in values]
main_full = results[("full", MAIN_CUTOFF, 90)]
main_active = results[("active", MAIN_CUTOFF, 90)]
sep_full_90 = results[("full", EXTRAPOLATION_CUTOFF, 90)]
sep_full_60 = results[("full", EXTRAPOLATION_CUTOFF, 60)]
sep_full_120 = results[("full", EXTRAPOLATION_CUTOFF, 120)]
main_full_90 = results[("full", MAIN_CUTOFF, 90)]
main_full_120 = results[("full", MAIN_CUTOFF, 120)]

lab_window = df[
    (df["invoice_ts"] >= EXTRAPOLATION_CUTOFF)
    & (df["invoice_ts"] < EXTRAPOLATION_CUTOFF + pd.Timedelta(days=90))
]
monthly_active = lab_window.groupby(
    lab_window["invoice_ts"].dt.to_period("M")
)["customer_id"].nunique()

lines = [
    "# Churn 标签审计 — UCI Online Retail II",
    "",
    "> 口径：特征窗 `[cutoff-12个月, cutoff)`；标签窗 `[cutoff, cutoff+N天)`；`churn=1` 当且仅当标签窗内 0 笔有效交易。",
    "> `full` cohort = 特征窗内至少 1 笔有效交易；`active` cohort = `[cutoff-180天, cutoff)` 内至少 1 笔有效交易。两套的特征值（订单数、recency、是否一次性）都只取 12 个月特征窗。",
    f"> 清洗后数据：{data_rows:,} 行有效交易、{data_customers:,} 名客户，时间范围 {data_min} ~ {data_max}（实时从数据计算）。",
    "",
    "## 1. 主口径与 cutoff 角色",
    "",
    f"- 主建模 cutoff：**{MAIN_CUTOFF.date()}**（淡季 + 数据较新），90 天流失率 **{main_full['churn_rate']:.2%}**（full cohort）。",
    f"- 同期验证：{VALIDATION_CUTOFF.date()}；含圣诞季外推验证：{EXTRAPOLATION_CUTOFF.date()}。",
    f"- 流失率的单点数字是**窗口季节的函数**，full cohort 90 天口径区间 **{min(rates_90['full']):.2%}–{max(rates_90['full']):.2%}**，主口径 **{main_full['churn_rate']:.2%}**。",
    "",
    "## 2. 滚动 cutoff × 90 天窗口（两套 cohort）",
    "",
    "| cutoff | 角色 | cohort_type | 特征窗起点 | cohort 客户数 | 流失人数 | 流失率 | 完整观测 |",
    "|---|---|---|---|---:|---:|---:|---|",
]
for c in CUTOFFS:
    for ctype in COHORT_TYPES:
        r = results[(ctype, c, 90)]
        observed = "是" if r["label_window_fully_observed"] else "否（右删失）"
        lines.append(
            f"| {c.date()} | {CUTOFF_ROLES[c]} | {ctype} | {r['feature_start'].date()} | "
            f"{r['cohort_size']:,} | {r['churn_count']:,} | {r['churn_rate']:.2%} | {observed} |"
        )

lines += [
    "",
    "## 3. 窗口敏感性（三 cutoff × 60/90/120 天 × 两套 cohort）",
    "",
    "| cutoff | cohort_type | 标签窗 | cohort 客户数 | 流失人数 | 流失率 | 完整观测 |",
    "|---|---|---|---:|---:|---:|---|",
]
for c in CUTOFFS:
    for ctype in COHORT_TYPES:
        for days in WINDOWS:
            r = results[(ctype, c, days)]
            observed = "是" if r["label_window_fully_observed"] else "否（右删失）"
            lines.append(
                f"| {c.date()} | {ctype} | {days} 天（至 {r['label_end'].date()}） | "
                f"{r['cohort_size']:,} | {r['churn_count']:,} | {r['churn_rate']:.2%} | {observed} |"
            )

lines += [
    "",
    f"### 两套 cohort 的流失率差异（90 天）",
    "",
]
for i, c in enumerate(CUTOFFS):
    f_rate = rates_90["full"][i]
    a_rate = rates_90["active"][i]
    lines.append(
        f"- {c.date()}（{CUTOFF_ROLES[c]}）：full {f_rate:.2%} vs active {a_rate:.2%}，差 {(a_rate - f_rate) * 100:+.2f}pp。"
    )
lines += [
    "",
    f"**建模选择：选 `active` cohort。** 理由：full cohort 在主 cutoff 的 recency 中位数为 {main_full['recency_median']:.1f} 天、P75 为 {main_full['recency_p75']:.1f} 天，包含大量早已流失的客户；他们被标为 churn 并非「将要流失」，模型会退化成用 recency 猜标签。active cohort 只保留 cutoff 前 180 天内仍有交易的客户，更贴近「现在该不该干预」的业务问题。full cohort 保留作为对照与外推验证，不用于主模型。",
    "",
    "### 季节性诊断（2011-09-09 标签窗内活跃客户）",
    "",
]
for month, count in monthly_active.items():
    lines.append(f"- {month}：{int(count):,} 名客户")
lines += [
    "",
    "9 月到 11 月活跃客户明显上升，说明 Q4 圣诞季带来大量回归客户；这解释了 60 天到 90 天流失率的大幅下降，以及 9 月 cutoff 低至 "
    f"{sep_full_90['churn_rate']:.2%} 的季节性假象。按真实结果报告，不通过改清洗规则消除。",
    "",
    "## 4. 一次性客户（主 cutoff 2011-06-09，90 天）",
    "",
    "| cohort_type | 流失组占比 | 留存组占比 |",
    "|---|---:|---:|",
]
for ctype in COHORT_TYPES:
    r = results[(ctype, MAIN_CUTOFF, 90)]
    lines.append(
        f"| {ctype} | {r['one_time_share_churn']:.2%} | {r['one_time_share_retained']:.2%} |"
    )
lines += [
    "",
    "## 5. Recency 分布（主 cutoff，距末次购买天数）",
    "",
    "| cohort_type | P25 | 中位数 | P75 |",
    "|---|---:|---:|---:|",
]
for ctype in COHORT_TYPES:
    r = results[(ctype, MAIN_CUTOFF, 90)]
    lines.append(
        f"| {ctype} | {r['recency_p25']:.1f} | {r['recency_median']:.1f} | {r['recency_p75']:.1f} |"
    )
lines += [
    "",
    "## 6. 时间窗约束确认（结构保证）",
    "",
    f"- 特征窗由 `< cutoff` 过滤构造，最大交易时间 {main_full['max_feature_ts']}，主 cutoff {MAIN_CUTOFF}："
    f"约束成立 = **{main_full['window_constraint_holds']}**。",
    "- 这是结构性保证，不是真正的泄漏测试——因为 `feat` 本来就是用 `< cutoff` 过滤出来的，该检查恒为真。",
    "- **真正的泄漏测试放到 D3 建模阶段**：用「打乱标签窗后 AUC 是否仍高」「去掉 recency 特征后 AUC 掉多少」来验证。",
    "",
    "## 7. 删失方向与结论",
    "",
    "- 右删失会把「未观测到的后续购买」误判为 churn，方向上是**高估**流失率。",
    f"- 主 cutoff full cohort 实测：90 天 {main_full['churn_rate']:.2%}，120 天 {main_full_120['churn_rate']:.2%}（"
    + ("完整观测" if main_full_120["label_window_fully_observed"] else "右删失")
    + "）。",
    f"- 9 月 cutoff full cohort 实测：60 天 {sep_full_60['churn_rate']:.2%}，90 天 {sep_full_90['churn_rate']:.2%}，120 天 {sep_full_120['churn_rate']:.2%}（右删失）。",
    f"- 结论：9 月 120 天虽右删失，实测 {sep_full_120['churn_rate']:.2%} 仍低于 90 天的 {sep_full_90['churn_rate']:.2%}，"
    "说明多出的 30 天带回的真实回归客户多于删失带来的偏差；不能把 120 天数字直接当作更高流失率解读。",
    "",
    "## 8. 验收对照",
    "",
    f"- 主 90 天流失率（full）**{main_full['churn_rate']:.2%}**；full cohort 区间 {min(rates_90['full']):.2%}–{max(rates_90['full']):.2%}，"
    f"active cohort 区间 {min(rates_90['active']):.2%}–{max(rates_90['active']):.2%}；"
    "流失率是窗口季节的函数，单点数字不再作为唯一验收依据。",
    f"- 时间窗约束：{'通过' if all(r['window_constraint_holds'] for r in results.values()) else '不通过'}（结构保证，非泄漏测试）。",
    "- 本轮未做 churn / uplift 建模，未改清洗规则，未动 `requirements/`。",
    "",
    "## 9. 限制",
    "",
    "- 这是 B2B 礼品批发商，客户复购间隔长，流失定义对窗口长度敏感。",
    "- Guest 订单不进入 cohort，可能低估整体流失；120 天窗口在 9 月 cutoff 下右删失。",
    "- 主模型使用 active cohort，full cohort 仅作对照与外推验证。",
]
OUT.write_text("\n".join(lines), encoding="utf-8")

print(f"Main cutoff: {MAIN_CUTOFF.date()} (role: {CUTOFF_ROLES[MAIN_CUTOFF]})")
for c in CUTOFFS:
    for ctype in COHORT_TYPES:
        r = results[(ctype, c, 90)]
        print(
            f"  {c.date()} {ctype:6s}: cohort={r['cohort_size']:,}, churn={r['churn_count']:,}, rate={r['churn_rate']:.2%}"
        )
print(f"90d range (full): {min(rates_90['full']):.2%}-{max(rates_90['full']):.2%}")
print(f"Wrote {OUT}")
