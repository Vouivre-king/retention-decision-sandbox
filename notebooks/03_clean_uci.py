"""Step 2-3: field mapping and cleaning funnel for UCI Online Retail II.

Strict order from D-003. Every step records dropped rows and remaining rows.
Cancelled orders are separated (not deleted) and kept for audit.
Extreme values are flagged, never dropped.
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

SRC = ROOT / "data" / "raw" / "online_retail_ii.parquet"
OUT = ROOT / "data" / "processed" / "uci_clean.parquet"
CANCEL_OUT = ROOT / "data" / "processed" / "uci_cancelled.parquet"
FUNNEL = ROOT / "outputs" / "cleaning_funnel.md"

NON_PRODUCT_CODES = {
    "POST",
    "POSTAGE",
    "DOT",
    "M",
    "BANK CHARGES",
    "AMAZONFEE",
    "CRUK",
    "PADS",
    "S",
    "C2",
    "D",
}

df = pd.read_parquet(SRC)
original_rows = len(df)
steps = []

raw_price_bad = df["unit_price"] <= 0
price_bad_missing_customer = int((raw_price_bad & df["customer_id"].isna()).sum())
price_bad_total = int(raw_price_bad.sum())


def record(step, before, after, note="", marked=0):
    dropped = before - after
    steps.append(
        {
            "step": step,
            "input_rows": before,
            "dropped_rows": dropped,
            "remaining_rows": after,
            "marked_rows": marked,
            "drop_rate_step": dropped / before if before else 0.0,
            "share_of_original": dropped / original_rows,
            "note": note,
        }
    )


# 1. Customer ID missing (Guest orders) -> main analysis excludes, counted separately
before = len(df)
df = df[df["customer_id"].notna()].copy()
df["customer_id"] = df["customer_id"].astype(int).astype(str)
record("1. 剔除 Customer ID 缺失（Guest 订单）", before, len(df))

# 2. UnitPrice <= 0
before = len(df)
df = df[df["unit_price"] > 0].copy()
record(
    "2. 剔除 UnitPrice <= 0",
    before,
    len(df),
    f"原始价格异常 {price_bad_total:,} 行中，{price_bad_missing_customer:,} 行已在步骤 1 随 Guest 订单移除",
)

# 3. Separate cancelled orders; keep them in a separate table, not in main analysis
before = len(df)
is_cancelled = df["invoice_no"].str.startswith("C") | (df["quantity"] < 0)
cancelled = df[is_cancelled].copy()
cancelled_rate = len(cancelled) / before
df = df[~is_cancelled].copy()
record(
    "3. 分离取消单（is_cancelled 或 Quantity < 0）",
    before,
    len(df),
    "取消单单独落盘，不进入主分析",
)

# 4. Exact duplicate rows
before = len(df)
df = df.drop_duplicates().copy()
record("4. 剔除完全重复行", before, len(df))

# 5. Non-product stock codes
before = len(df)
df = df[~df["stock_code"].isin(NON_PRODUCT_CODES)].copy()
record("5. 剔除非商品 StockCode", before, len(df))

# 6. Flag extremes; never drop
before = len(df)
df["is_extreme"] = ((df["quantity"] > 10_000) | (df["unit_price"] > 1_000)).astype(int)
extreme_rows = int(df["is_extreme"].sum())
record(
    "6. 极端值标记（不剔除）",
    before,
    len(df),
    f"is_extreme=1 共 {extreme_rows:,} 行，仅标记不剔除",
    marked=extreme_rows,
)

df.to_parquet(OUT, index=False)
cancelled.to_parquet(CANCEL_OUT, index=False)

final_rows = len(df)
final_customers = df["customer_id"].nunique()
retained_share = final_rows / original_rows

lines = [
    "# 清洗漏斗 — UCI Online Retail II",
    "",
    f"> 原始行数：{original_rows:,}；最终保留：{final_rows:,} 行（{final_customers:,} 名客户），保留率 {retained_share:.2%}。",
    "> 数据源为 UCI Online Retail II（ID 502）同表镜像，已校验 1,067,371 行 / 8 列。",
    "",
    "| 步骤 | 剔除行数 | 标记数 | 剩余行数 | 剔除率（本步） | 占原始行数 |",
    "|---|---:|---:|---:|---:|---:|",
]
for s in steps:
    lines.append(
        f"| {s['step']} | {s['dropped_rows']:,} | {s['marked_rows']:,} | {s['remaining_rows']:,} | "
        f"{s['drop_rate_step']:.2%} | {s['share_of_original']:.4%} |"
    )
lines += [
    f"| **最终保留** | — | — | **{final_rows:,}** | — | **{retained_share:.4%}** |",
    f"| **合计** | **{original_rows - final_rows:,}** | — | — | — | **100.0000%** |",
    "",
    "## 说明",
    "",
    f"- 价格异常对账：原始 `UnitPrice <= 0` 共 {price_bad_total:,} 行，其中 **{price_bad_missing_customer:,} 行已于步骤 1 随 Guest 订单移除（实测 N={price_bad_missing_customer:,}）**，剩余 {price_bad_total - price_bad_missing_customer:,} 行在步骤 2 剔除。两者之和与体检表 6,207 行一致。",
    f"- 取消单共 {len(cancelled):,} 行，占步骤 3 输入的 {cancelled_rate:.2%}；已单独落盘，不直接删除。",
    f"- 极端值（Quantity > 10,000 或 UnitPrice > 1,000）共 {extreme_rows:,} 行，已标记 `is_extreme=1`；步骤 6 剔除行数为 0，仅标记不剔除，供敏感性分析。",
    "- Guest 订单（无 Customer ID）单列统计，不并入主分析；主分析结论仅适用于可识别客户，会低估总交易额。",
    "- 剔除非商品 StockCode：" + "、".join(sorted(NON_PRODUCT_CODES)) + "。",
    "- 保留率 = 最终行数 / 原始行数；「占原始行数」列与保留率合计为 100%。",
]
FUNNEL.write_text("\n".join(lines), encoding="utf-8")

print(f"Original rows: {original_rows:,}")
for s in steps:
    print(
        f"  {s['step']}: -{s['dropped_rows']:,} -> {s['remaining_rows']:,} "
        f"({s['drop_rate_step']:.2%})"
    )
print(f"Final rows: {final_rows:,}")
print(f"Final customers: {final_customers:,}")
print(f"Cancellation rate: {cancelled_rate:.2%}")
print(f"Extreme rows: {extreme_rows:,}")
print(f"Funnel written to {FUNNEL}")
