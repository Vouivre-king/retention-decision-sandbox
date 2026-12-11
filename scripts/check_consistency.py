"""全仓一致性检查：outputs/*.md + requirements/*.md 的声明值 vs parquet 实算值。

- 容差 0.5%（相对误差），报告 outputs/consistency_report.md
- 扫描合成时代旧数字字面值，以及废弃术语（四象限 / 个体 uplift 分位数 /
  合成干预日志作为主分析口径时）
- 字面模式只定义在脚本里，报告用代号引用，避免报告自身触发命中
- 数字不一致、旧数字残留、废弃术语有效命中 -> 退出码非 0
- smoke_test.py 会调用本脚本，故本检查失败会让看板验收一并失败

运行：python scripts/check_consistency.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

# Windows GBK 控制台默认编码无法输出中文与「→」，显式改 UTF-8。
# hasattr 守卫：被测试框架换成无 reconfigure 的流时不要崩。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
REQ = ROOT / "requirements"
sys.path.insert(0, str(ROOT / "app"))
import simulator  # noqa: E402  (纯函数，顶层无副作用)

TOL = 0.005
REPORT = OUT / "consistency_report.md"

# 干净 clone 里 data/processed 为空（.gitignore 排除）。先给友好提示再退出，
# 不把 FileNotFoundError 堆栈抛给评审。退出码 2 = 前置条件缺失，区别于「检查不通过」的 1。
REQUIRED_PARQUETS = (
    "uci_clean.parquet",
    "churn_labels_active.parquet",
    "churn_labels_full.parquet",
    "churn_scores.parquet",
    "auc_summary.parquet",
    "roi_budget_curve.parquet",
    "pipeline_summary.parquet",
    "feature_importance.parquet",
)


def require_processed_data() -> None:
    missing = [name for name in REQUIRED_PARQUETS if not (PROC / name).exists()]
    if missing:
        print("[PRECHECK] data/processed/*.parquet not found.")
        print("Run the pipeline first: see README → Quickstart (steps 1-8).")
        print("Missing: " + ", ".join(missing))
        raise SystemExit(2)

# 合成时代遗留值的字面模式（不写进报告）
STALE_PATTERNS = [
    r"(?<![\d.])16,?345(?![\d.])",
    r"(?<![\d.])1,?995(?![\d.])",
    r"(?<![\d.])31\.88(?![\d.])",
    r"(?<![\d.])51\.3(?![\d.])",
    r"(?<![\d.])289\.1(?![\d.])",
]

# 废弃术语：报告只用代号 A/B/C 引用，不复制字面值，避免报告自身命中。
# C 的正则刻意比术语本身宽（匹配「干预日志」），否则逐字匹配「合成干预日志」
# 会让它永远带着 synthetic 标记、永远豁免，失去「作为主分析口径时」的判定能力。
DEPRECATED_TERMS = [
    ("A", re.compile(r"四\s*象限")),
    ("B", re.compile(r"(?:个体(?:级)?\s*)?uplift\s*分位数")),
    ("C", re.compile(r"干预\s*日志")),
]

# 已明确标注「废弃 / 非主口径 / 合成演示」的提及不算有效命中。
# 例如 RTM 的 ~~四象限~~ → 改为、user_stories 的「已移除」、UAT 的「不在范围」、
# BRD 的「固定种子合成干预日志」（本身即 synthetic 标注）。
EXEMPT_MARKERS = (
    "已移除", "移除", "废弃", "不采用", "不展示", "不在范围", "口径变更",
    "改为", "~~", "原「", "归档", "非主口径", "不声称", "仅方法验证",
    "历史", "无个体", "原 ",
)
TERM_C_EXEMPT = ("合成", "synthetic", "模拟", "演示", "标注", "非真实", "合成数据")
# 出现这些表述时视为「作为主分析口径」，覆盖上面的豁免（防把废弃术语重新请回来）。
# 注意不要放「真实 A/B」这类词：废弃说明里常用它当"为什么废弃"的证据，会误判。
PRIMARY_MARKERS = ("主分析口径", "主口径", "主数据源")

# 旧数字字面值若明确标注「已作废」等，属可追溯的历史说明，不算残留。
STALE_EXEMPT_MARKERS = ("已作废", "作废", "归档")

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


def scan_deprecated_terms(docs: list[tuple[Path, str]]) -> tuple[list[tuple[str, str, int, str]], list[tuple[str, str, int, str]]]:
    """返回 (有效命中, 已豁免提及)，元素为 (代号, 文件名, 行号, 原因)。"""
    active: list[tuple[str, str, int, str]] = []
    exempt: list[tuple[str, str, int, str]] = []
    for code, rx in DEPRECATED_TERMS:
        for path, text in docs:
            for i, line in enumerate(text.splitlines(), 1):
                if not rx.search(line):
                    continue
                forced = any(m in line for m in PRIMARY_MARKERS)
                excused = any(m in line for m in EXEMPT_MARKERS)
                if code == "C":
                    excused = excused or any(m in line for m in TERM_C_EXEMPT)
                item = (code, path.name, i, "主分析口径" if forced else
                        ("已标注废弃/非主口径" if excused else "未标注"))
                (active if (forced or not excused) else exempt).append(item)
    return sorted(set(active)), sorted(set(exempt))


def run() -> tuple[bool, list[str]]:
    require_processed_data()
    actual = compute_actuals()
    out_mds = sorted(OUT.glob("*.md"))
    req_mds = sorted(REQ.glob("*.md"))
    mds = out_mds + req_mds
    docs = [(p, p.read_text(encoding="utf-8")) for p in mds]

    # 合成遗留字面值扫描（报告不复制字面值）
    stale_active: list[str] = []
    stale_exempt: list[str] = []
    for pat in STALE_PATTERNS:
        rx = re.compile(pat)
        for path, text in docs:
            for i, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    target = (stale_exempt if any(m in line for m in STALE_EXEMPT_MARKERS)
                              else stale_active)
                    target.append(f"{path.name}:{i}")
    stale_active, stale_exempt = sorted(set(stale_active)), sorted(set(stale_exempt))

    term_active, term_exempt = scan_deprecated_terms(docs)

    rows: list[tuple[str, str, str, str, bool]] = []
    all_ok = not stale_active and not term_active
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
        f"- 扫描范围：`outputs/*.md` {len(out_mds)} 份 + `requirements/*.md` {len(req_mds)} 份，"
        f"共 {len(mds)} 份；容差 **0.5%**",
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
        f"**{'0 有效命中' if not stale_active else f'{len(stale_active)} 有效命中'}**；"
        f"已标注作废而豁免 {len(stale_exempt)} 处。",
    ]
    if stale_active:
        lines.append("")
        lines.append("有效命中位置：" + ", ".join(stale_active))
    if stale_exempt:
        lines.append("")
        lines.append("作废标注位置：" + ", ".join(stale_exempt))
    lines.append("")
    lines.append("（合成产物已归档至 `archive/synthetic_pipeline/`，不得在正式产物复现。）")

    # 报告只写代号，不复制术语字面值，否则报告自身会成为下一个命中。
    lines += [
        "",
        f"废弃术语检查（{len(DEPRECATED_TERMS)} 项，代号 A/B/C；字面模式见 "
        "`scripts/check_consistency.py`）："
        f"**{'0 有效命中' if not term_active else f'{len(term_active)} 有效命中'}**；"
        f"已标注废弃/非主口径而豁免 {len(term_exempt)} 处。",
        "",
        "| 代号 | 有效命中 | 豁免提及 | 状态 |",
        "|---|---:|---:|---|",
    ]
    for code, _ in DEPRECATED_TERMS:
        n_active = sum(1 for h in term_active if h[0] == code)
        n_exempt = sum(1 for h in term_exempt if h[0] == code)
        lines.append(f"| {code} | {n_active} | {n_exempt} | "
                     f"{'PASS' if not n_active else 'FAIL'} |")
    lines.append("")
    lines.append("判定：未标注废弃且被当作主分析口径使用的提法才算有效命中；"
                 "带「已移除 / 改为 / 不在范围 / synthetic 标注」等上下文的历史说明豁免。")
    if term_active:
        lines.append("")
        lines.append("有效命中位置：" + ", ".join(
            f"{code} {name}:{i}（{why}）" for code, name, i, why in term_active))
    if term_exempt:
        lines.append("")
        lines.append("豁免位置：" + ", ".join(
            f"{code} {name}:{i}" for code, name, i, _ in term_exempt))
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return all_ok, lines


def main() -> int:
    ok, lines = run()
    print("\n".join(lines[:6]))
    print(f"Report: {REPORT.relative_to(ROOT)}")
    if not ok:
        print("FAIL: inconsistent declarations, stale synthetic values, or "
              "active deprecated terminology.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
