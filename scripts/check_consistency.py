"""全仓数字一致性检查：outputs/*.md 的声明值 vs data/processed parquet 实算值。

- 容差 0.5%（相对误差），报告 outputs/consistency_report.md
- 另外扫描 outputs/*.md 中是否残留合成时代的旧数字字面值（只在脚本里定义模式，
  报告不复制这些字面值，避免报告自身触发命中）
- 不一致或发现遗留值 -> 退出码非 0；smoke_test.py 会调用本脚本

运行：python scripts/check_consistency.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT / "app"))
import simulator  # noqa: E402  (纯函数，顶层无副作用)

TOL = 0.005
REPORT = OUT / "consistency_report.md"

# 合成时代遗留值的字面模式（不写进报告）
STALE_PATTERNS = [
    r"(?<![\d.])16,?345(?![\d.])",
    r"(?<![\d.])1,?995(?![\d.])",
    r"(?<![\d.])31\.88(?![\d.])",
    r"(?<![\d.])51\.3(?![\d.])",
    r"(?<![\d.])289\.1(?![\d.])",
]

# 每项检查：指标名、从 md 抽取声明值的正则（含捕获组）、实算值键
# 正则针对各报告实际措辞，捕获组拿到的数字才参与比对，避免把注释/区间误当声明值。
CHECKS = [
    ("原始行数", [
        r"原始行数[：:]?\s*([\d,]{7,})",
        r"总行数[^\d]{0,10}([\d,]{7,})",
        r"\*\*([\d,]{7,})\*\* 行 / 8 列",
    ], "raw_rows"),
    ("清洗后行数", [
        r"清洗后[^\n]{0,20}?([\d,]{6,})\s*行",
        r"最终保留[：:\s*]*([\d,]{6,})",
        r"\*\*([\d,]{6,})\*\* 行",
        r"([\d,]{6,}) valid rows",
        r"valid_rows\s*\|\s*([\d,]+)",
    ], "valid_rows"),
    ("清洗后客户数", [
        r"清洗后[^\n]{0,40}?([\d,]{4,})\s*名客户",
        r"\*\*([\d,]{4,})\s*客户\*\*",
        r"valid rows, ([\d,]+) customers",
    ], "customers"),
    ("active cohort 90 天流失率（%）", [
        r"active cohort 主口径[^\n]{0,30}?([\d]+\.[\d]{1,2})\s*%",
        r"active cohort @ 2011-06-09[^\n]{0,60}?流失率\s*([\d]+\.[\d]{1,2})\s*%",
        r"训练集[^\n]{0,80}?流失率\s*\*\*([\d]+\.[\d]{1,2})%\*\*",
    ], "churn_active"),
    ("full cohort 90 天流失率（%）", [
        r"([\d]+\.[\d]{1,2})%\*\*（full cohort）",
        r"June cutoff[^\n]{0,60}?([\d]+\.[\d]{1,2})\s*%",
    ], "churn_full"),
    ("9 月窗口 full 流失率（%）", [
        r"September cutoff[^\n]{0,60}?([\d]+\.[\d]{1,2})\s*%",
    ], "churn_sept"),
    ("训练 OOF AUC（XGBoost）", [
        r"Train OOF \(5-fold\) \| xgboost \| ([\d.]+)",
        r"训练 OOF \| XGBoost \| ([\d.]+)",
    ], "auc_oof"),
    ("外推整体 AUC", [
        r"外推 AUC\*\*：([0-9.]+)",
    ], "auc_overall"),
    ("全新客户 AUC", [
        r"全新客户（AUC ([0-9.]+)）",
    ], "auc_new"),
    ("平均 M1 留存（%）", [
        r"平均 M1 留存 ([\d.]+)%",
    ], "m1"),
    ("最新月收入指数（前 3 月 = 100）", [
        r"收入指数 ([\d.]+)（前 3 月均值 = 100）",
        r"Revenue index[^\n]{0,200}?\*\*([\d.]+)\*\*（Critical）",
    ], "revenue_index"),
    ("月末快照 90 天未活跃率（%）", [
        r"月末快照口径 ([\d.]+)%",
        r"\*\*([\d.]+)%\*\*（Critical）",
    ], "inactive_snapshot"),
    ("C 策略 8k 利润（GBP）", [
        r"达到峰值 \*\*([\d,]+) GBP\*\*",
        r"£8,000 = ([\d,]+)",
    ], "profit_8k"),
    ("8k 盈亏平衡 response_cap", [
        r"response_cap[^\n]{0,80}?(?:≥|exceeds)\s*\**\s*(0\.\d+)",
        r"response cap[^\n]{0,80}?exceeds\s*\**\s*(0\.\d+)",
    ], "breakeven_cap"),
]


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    """秩公式 AUC（含并列平均秩），不依赖 sklearn。"""
    pos = np.asarray(y) == 1
    npos, nneg = int(pos.sum()), int((~pos).sum())
    ranks = pd.Series(np.asarray(p)).rank().to_numpy()
    return float((ranks[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def compute_actuals() -> dict[str, float]:
    pipe = pd.read_parquet(PROC / "pipeline_summary.parquet").iloc[0]
    active = pd.read_parquet(PROC / "churn_labels_active.parquet")
    full = pd.read_parquet(PROC / "churn_labels_full.parquet")
    scores = pd.read_parquet(PROC / "churn_scores.parquet")
    aucs = pd.read_parquet(PROC / "auc_summary.parquet").iloc[0]
    roi = pd.read_parquet(PROC / "roi_budget_curve.parquet")

    tx = pd.read_parquet(PROC / "uci_clean.parquet")
    tx["invoice_ts"] = pd.to_datetime(tx["invoice_ts"])
    tx["revenue"] = tx["quantity"] * tx["unit_price"]
    tx["month"] = tx["invoice_ts"].dt.to_period("M").dt.to_timestamp()

    # 9 月 cutoff full cohort，口径同 notebooks/04_churn_label_audit.py
    cut = pd.Timestamp("2011-09-09")
    feat = tx[(tx["invoice_ts"] >= cut - pd.DateOffset(months=12))
              & (tx["invoice_ts"] < cut)].groupby("customer_id")["invoice_no"].nunique()
    label = tx[(tx["invoice_ts"] >= cut)
               & (tx["invoice_ts"] < cut + pd.DateOffset(days=90))]["customer_id"].unique()
    sept = float((~feat.index.isin(label)).mean() * 100)

    # 月均 M1 留存，口径同 app/data_loader.cohort_retention()
    t = tx.dropna(subset=["customer_id"]).copy()
    first = t.groupby("customer_id")["invoice_ts"].min().dt.to_period("M").dt.to_timestamp()
    t["cohort_month"] = t["customer_id"].map(first)
    t["ci"] = ((t["month"].dt.year - t["cohort_month"].dt.year) * 12
               + (t["month"].dt.month - t["cohort_month"].dt.month))
    t = t[t["ci"] >= 0]
    sizes = t.groupby("cohort_month")["customer_id"].nunique()
    counts = t.groupby(["cohort_month", "ci"])["customer_id"].nunique().unstack(fill_value=0)
    ret = counts.div(sizes, axis=0) * 100
    last = t["month"].max()
    for c in ret.index:
        ret.loc[c, ret.columns > (last.year - c.year) * 12 + (last.month - c.month)] = np.nan

    monthly = tx.groupby("month").agg(
        active=("customer_id", "nunique"),
        orders=("invoice_no", "nunique"),
        revenue=("revenue", "sum"),
    )
    idx = (monthly["revenue"] / monthly["revenue"].iloc[:3].mean() * 100).round(1)
    snaps = []
    for mo in monthly.index:
        me = mo + pd.offsets.MonthEnd(0)
        last_ts = tx.loc[tx["invoice_ts"] <= me].groupby("customer_id")["invoice_ts"].max()
        snaps.append(float(((me - last_ts).dt.days > 90).mean() * 100))

    train = scores[scores["cohort"] == "train"]
    c8 = roi[roi["budget"] == 8000]

    return {
        "raw_rows": float(pipe["raw_rows"]),
        "valid_rows": float(pipe["valid_rows"]),
        "customers": float(pipe["customers"]),
        "churn_active": float(active["churn"].mean() * 100),
        "churn_full": float(full["churn"].mean() * 100),
        "churn_sept": sept,
        "auc_oof": _auc(train["churn"].to_numpy(), train["churn_prob_oof"].to_numpy()),
        "auc_overall": float(aucs["overall"]),
        "auc_new": float(aucs["new"]),
        "m1": float(ret[1].mean()),
        "revenue_index": float(idx.iloc[-1]),
        "inactive_snapshot": round(snaps[-1], 1),
        "profit_8k": float(c8["incremental_profit"].iloc[0]),
        "breakeven_cap": float(simulator.breakeven_cap(8000, simulator.default_params())),
    }


def _num(text: str) -> float:
    return float(text.replace(",", "").replace(" ", ""))


def run() -> tuple[bool, list[str]]:
    actual = compute_actuals()
    mds = sorted(OUT.glob("*.md"))
    docs = [(p, p.read_text(encoding="utf-8")) for p in mds]

    # 合成遗留字面值扫描（报告不复制字面值）
    stale_hits: list[str] = []
    for pat in STALE_PATTERNS:
        rx = re.compile(pat)
        for path, text in docs:
            for i, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    stale_hits.append(f"{path.name}:{i}")
    stale_hits = sorted(set(stale_hits))

    rows: list[tuple[str, str, str, str, bool]] = []
    all_ok = not stale_hits
    for label, patterns, key in CHECKS:
        hits: list[tuple[str, int, float]] = []
        rx_list = [re.compile(p) for p in patterns]
        for path, text in docs:
            for i, line in enumerate(text.splitlines(), 1):
                for rx in rx_list:
                    for m in rx.finditer(line):
                        try:
                            hits.append((path.name, i, _num(m.group(1))))
                        except ValueError:
                            continue
        if not hits:
            rows.append((label, "未声明", f"{actual[key]:.4f}", "—", False))
            all_ok = False
            continue
        bad = [h for h in hits if abs(h[2] - actual[key]) / abs(actual[key]) > TOL]
        declared = "; ".join(f"{v:g} ({f}:{i})" for f, i, v in hits[:3])
        if len(hits) > 3:
            declared += f" 等 {len(hits)} 处"
        err = max(abs(h[2] - actual[key]) / abs(actual[key]) for h in hits)
        ok = not bad
        rows.append((label, declared, f"{actual[key]:.4f}", f"{err:.2%}", ok))
        all_ok &= ok

    lines = [
        "# 全仓数字一致性检查（D8-3）",
        "",
        f"- 扫描范围：`outputs/*.md`，共 {len(mds)} 份；容差 **0.5%**",
        f"- 实算来源：`data/processed/*.parquet`（+ `app/simulator.py` 纯函数）",
        f"- 结论：**{'PASS' if all_ok else 'FAIL'}**",
        "",
        "| 指标 | 声明值（文件:行） | 实算值 | 最大相对误差 | 是否一致 |",
        "|---|---|---:|---:|---|",
    ]
    for label, declared, real, err, ok in rows:
        lines.append(f"| {label} | {declared} | {real} | {err} | {'PASS' if ok else 'FAIL'} |")
    lines += [
        "",
        f"合成时代遗留字面值扫描（{len(STALE_PATTERNS)} 个模式）："
        f"**{'0 命中' if not stale_hits else f'{len(stale_hits)} 命中'}**",
    ]
    if stale_hits:
        lines.append("")
        lines.append("命中位置：" + ", ".join(stale_hits))
        lines.append("")
        lines.append("（合成产物已归档至 `archive/synthetic_pipeline/`，不得在 `outputs/` 复现。）")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return all_ok, lines


def main() -> int:
    ok, lines = run()
    print("\n".join(lines[:6]))
    print(f"Report: {REPORT.relative_to(ROOT)}")
    if not ok:
        print("FAIL: inconsistent declarations or stale synthetic values.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
