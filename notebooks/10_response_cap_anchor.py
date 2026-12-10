"""WB_NEXT_9 — Part A/B: turn the negative uplift result into a narrative asset,
and anchor the ASSUMED response_cap with the REAL Hillstrom A/B effect.

Part A: outputs/uplift_appendix.md (bilingual; 3 separated findings + conclusion),
        and a pointer at the opening of uplift_report.md section 11.
Part B: B1 Hillstrom overall ATE (abs / rel / z / Newcombe 95% CI);
        B2 three conversion lenses (relative / absolute / visit-path), each judged;
        B3 response_cap grid over the Hillstrom-anchored [0.005, 0.44], three
           strategies at the established optimal budget GBP 8,000, plus the
           sub-interval where uplift-first beats "no investment" (profit = 0);
        B4 outputs/figures/response_cap_robustness.png + section 8 in roi_report.md.

Independent implementation: this script deliberately does NOT import
06_roi_simulator.py (that module writes reports at import time). The customer
table / economics / simulate functions below are copied verbatim from 06, with
assertions against published 06 numbers so drift is caught.

No Criteo, no churn/label/cleaning changes, no Streamlit, no target shopping.
"""
import hashlib
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

HILL_RAW = ROOT / "data" / "raw" / "hillstrom_email_marketing.csv"
HILL_SHA = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
SCORES = ROOT / "data" / "processed" / "churn_scores.parquet"
CLEAN = ROOT / "data" / "processed" / "uci_clean.parquet"
APPENDIX = ROOT / "outputs" / "uplift_appendix.md"
UPLIFT_REPORT = ROOT / "outputs" / "uplift_report.md"
ROI_REPORT = ROOT / "outputs" / "roi_report.md"
PARAMS_DOC = ROOT / "outputs" / "roi_parameters.md"
FIG = ROOT / "outputs" / "figures" / "response_cap_robustness.png"
OUT_EFFECT = ROOT / "data" / "processed" / "hillstrom_overall_effect.parquet"
OUT_SCAN = ROOT / "data" / "processed" / "response_cap_scan.parquet"

SEED = 20261210
Z = norm.ppf(0.975)
BASE_BUDGET = 8000  # established optimum in 06 (roi_report.md section 4)
GRID = [0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.12, 0.20, 0.30, 0.44]
UCI_CHURN_BASE = 0.501  # PROJECT_STATE §3: active cohort @ 2011-06-09
BUDGET_GRID = list(range(1000, 25001, 1000))
STRATEGIES = ["A_all", "B_high_risk", "C_uplift_first"]
COLORS = {"A_all": "#4C78A8", "B_high_risk": "#F58518", "C_uplift_first": "#54A24B"}

# Copied verbatim from 06_roi_simulator.py (all values ASSUMPTION).
PARAMS = {
    "discount_face": {"value": 20.0, "unit": "GBP", "basis": "ASSUMPTION", "range": [5.0, 60.0]},
    "redemption_rate": {"value": 0.35, "unit": "share", "basis": "ASSUMPTION", "range": [0.10, 0.70]},
    "contact_cost": {"value": 2.5, "unit": "GBP", "basis": "ASSUMPTION", "range": [0.5, 8.0]},
    "gross_margin": {"value": 0.35, "unit": "share", "basis": "ASSUMPTION", "range": [0.15, 0.60]},
    "response_cap": {"value": 0.12, "unit": "prob", "basis": "ASSUMPTION", "range": [0.005, 0.44]},
    "churn_window_days": {"value": 90, "unit": "days", "basis": "D-003b", "range": [60, 120]},
    "offer_intensity": {"value": 0.60, "unit": "0-1", "basis": "ASSUMPTION", "range": [0.2, 1.0]},
    "one_time_multiplier": {"value": 0.70, "unit": "factor", "basis": "ASSUMPTION", "range": [0.3, 1.0]},
    "saturation_k": {"value": 2.5, "unit": "coef", "basis": "ASSUMPTION", "range": [1.0, 5.0]},
}
RESPONSE_SHAPE = "saturating"
EXTERNAL_CUTOFF = pd.Timestamp("2011-09-09")


# ---------------------------------------------------------------- helpers
def wilson(k, n, z=Z):
    """Wilson score interval for a single proportion (same as 08)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def newcombe_diff(k1, n1, k2, n2):
    """Newcombe hybrid-score 95% CI for p1 - p2 (same as 08)."""
    p1 = k1 / n1 if n1 else 0.0
    p2 = k2 / n2 if n2 else 0.0
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    return p1 - p2, l1 - u2, u1 - l2


def two_prop_z(k1, n1, k0, n0):
    """Pooled two-proportion z statistic."""
    p1, p0 = k1 / n1, k0 / n0
    pool = (k1 + k0) / (n1 + n0)
    se = np.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n0))
    return (p1 - p0) / se


# 06 replica: customer table, economics, simulate -------------------------
def build_customer_table():
    scores = pd.read_parquet(SCORES)
    clean = pd.read_parquet(CLEAN)
    clean["invoice_ts"] = pd.to_datetime(clean["invoice_ts"])
    valid = clean[(clean["invoice_ts"] >= EXTERNAL_CUTOFF - pd.DateOffset(months=12))
                  & (clean["invoice_ts"] < EXTERNAL_CUTOFF)]
    g = valid.groupby("customer_id")
    features = pd.DataFrame({
        "frequency": g["invoice_no"].nunique(),
        "monetary": g.apply(lambda x: float((x["quantity"] * x["unit_price"]).sum()), include_groups=False),
        "avg_order_value": g.apply(
            lambda x: float((x["quantity"] * x["unit_price"]).sum() / x["invoice_no"].nunique()),
            include_groups=False),
        "is_uk": (g["country"].first() == "United Kingdom").astype(int),
    })
    train = scores[scores["cohort"] == "train"]
    ext = scores[scores["cohort"] == "external"].copy()
    pi_train = float(train["churn"].mean())
    pi_test = float(ext["churn"].mean())
    offset = np.log((pi_test / (1 - pi_test)) / (pi_train / (1 - pi_train)))
    p = ext["churn_prob_external"].to_numpy()
    ext["churn_prob"] = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + offset)))
    table = ext.merge(features, left_on="customer_id", right_index=True, how="left")
    table["is_one_time"] = (table["frequency"] == 1).astype(int)
    return table


def assumed_uplift(table, params):
    intensity_factor = 1 - np.exp(-params["saturation_k"]["value"] * params["offer_intensity"]["value"])
    pers = 4 * table["churn_prob"].to_numpy() * (1 - table["churn_prob"].to_numpy())
    seg = np.where(table["is_one_time"].to_numpy().astype(bool),
                   params["one_time_multiplier"]["value"], 1.0)
    window = 90.0 / params["churn_window_days"]["value"]
    return params["response_cap"]["value"] * intensity_factor * pers * seg * window


def simulate(strategy, budget, table, params):
    uplift = assumed_uplift(table, params)
    value = table["avg_order_value"].to_numpy() * params["gross_margin"]["value"]
    unit_cost = params["contact_cost"]["value"] + params["redemption_rate"]["value"] * params["discount_face"]["value"]
    profit = uplift * value - unit_cost
    frame = pd.DataFrame({
        "customer_id": table["customer_id"].to_numpy(),
        "uplift": uplift, "value": value, "expected_profit": profit,
    })
    if strategy == "A_all":
        order = np.random.default_rng(SEED).permutation(len(frame))
        frame = frame.iloc[order]
    elif strategy == "B_high_risk":
        frame = frame.iloc[np.argsort(-table["churn_prob"].to_numpy())]
    elif strategy == "C_uplift_first":
        frame = frame.iloc[np.argsort(-profit)]
    else:
        raise ValueError(strategy)
    tot = 0.0
    sel_profit = 0.0
    reached = 0
    for row in frame.itertuples(index=False):
        if tot + unit_cost > budget:
            continue
        tot += unit_cost
        sel_profit += row.expected_profit
        reached += 1
    return {"incremental_profit": float(sel_profit), "reached": reached}


def with_cap(cap):
    p = {k: dict(v) for k, v in PARAMS.items()}
    p["response_cap"]["value"] = float(cap)
    return p


# ---------------------------------------------------------------- B1: Hillstrom ATE
assert hashlib.sha256(HILL_RAW.read_bytes()).hexdigest() == HILL_SHA
hill = pd.read_csv(HILL_RAW)
hill["t"] = (hill["segment"] != "No E-Mail").astype(int)
assert len(hill) == 64000

effects = []
for target in ["conversion", "visit"]:
    k1, n1 = int(hill.loc[hill.t == 1, target].sum()), int((hill.t == 1).sum())
    k0, n0 = int(hill.loc[hill.t == 0, target].sum()), int((hill.t == 0).sum())
    p1, p0 = k1 / n1, k0 / n0
    diff, lo, hi = newcombe_diff(k1, n1, k0, n0)
    effects.append({
        "target": target, "treat_k": k1, "treat_n": n1, "treat_rate": p1,
        "ctrl_k": k0, "ctrl_n": n0, "ctrl_rate": p0,
        "abs_diff": diff, "rel_lift": diff / p0, "z": two_prop_z(k1, n1, k0, n0),
        "ci_lo": lo, "ci_hi": hi,
    })
eff = pd.DataFrame(effects)
eff.to_parquet(OUT_EFFECT, index=False)
c = eff.set_index("target").loc["conversion"]
v = eff.set_index("target").loc["visit"]
# Overall (both arms) base rates, consistent with uplift_report.md section 11.
overall = {t: float(hill[t].mean()) for t in ["conversion", "visit"]}
overall_events = {t: int(hill[t].sum()) for t in ["conversion", "visit"]}

# ---------------------------------------------------------------- B2: three lenses
relative_mapped = c.rel_lift * (1 - UCI_CHURN_BASE)   # 0.8653 * 0.499 = 0.432
absolute_mapped = float(c.abs_diff)                    # 0.00496
visit_lift = float(v.abs_diff)
conv_given_visit = float(hill.loc[hill.visit == 1, "conversion"].mean())
path_mapped = visit_lift * conv_given_visit            # 0.0609 * 0.0615 = 0.0037
lenses = pd.DataFrame([
    {"lens": "relative_lift", "formula": f"{c.rel_lift:.4f} x (1 - {UCI_CHURN_BASE:.3f})",
     "mapped_cap": relative_mapped, "verdict": "REJECT: pushes retention from 49.9% to ~93%, infeasible"},
    {"lens": "absolute_lift", "formula": "Hillstrom conversion abs diff",
     "mapped_cap": absolute_mapped, "verdict": "TOO CONSERVATIVE: 24x smaller than current 0.12"},
    {"lens": "conversion_path", "formula": f"visit lift {visit_lift:.4f} x P(conv|visit) {conv_given_visit:.4f}",
     "mapped_cap": path_mapped, "verdict": "CLOSEST FUNNEL ANALOGY, but still needs visit->repurchase assumption"},
])

# ---------------------------------------------------------------- B3: cap scan
customers = build_customer_table()
assert len(customers) == 2775
# drift guard against 06 published numbers
assert abs(simulate("C_uplift_first", 5000, customers, with_cap(0.12))["incremental_profit"] - 6498.65) < 1.0
assert abs(simulate("C_uplift_first", 8000, customers, with_cap(0.12))["incremental_profit"] - 6838.0) < 1.0

rows = []
for cap in GRID:
    params = with_cap(cap)
    rec = {"response_cap": cap}
    for s in STRATEGIES:
        rec[s] = simulate(s, BASE_BUDGET, customers, params)["incremental_profit"]
    # per-cap re-optimised budget (secondary column; primary scan holds budget fixed)
    rec["C_opt_budget"] = max(BUDGET_GRID, key=lambda b: simulate("C_uplift_first", b, customers, params)["incremental_profit"])
    rows.append(rec)
scan = pd.DataFrame(rows)
scan.to_parquet(OUT_SCAN, index=False)


def c_profit(cap):
    return simulate("C_uplift_first", BASE_BUDGET, customers, with_cap(cap))["incremental_profit"]


lo, hi = 0.0, 0.44
for _ in range(50):
    mid = (lo + hi) / 2
    if c_profit(mid) < 0:
        lo = mid
    else:
        hi = mid
breakeven = (lo + hi) / 2

# ---------------------------------------------------------------- Part A: appendix
scan_md = "\n".join(
    f"| {r.response_cap:.3f} | {r.A_all:+,.0f} | {r.B_high_risk:+,.0f} | {r.C_uplift_first:+,.0f} | {r.C_opt_budget:,} |"
    for r in scan.itertuples()
)

appendix = f"""# Uplift 附录：阴性结果该怎么对外讲（中英双语）

> 数据：Hillstrom Email Marketing 真实 A/B（n=64,000，邮件组 {int(c.treat_n):,} / 对照组 {int(c.ctrl_n):,}）。
> 本附录由 `notebooks/10_response_cap_anchor.py` 生成；统计细节见 `uplift_report.md` 第 7、9、11 节。

## 一句话结论

**干预整体有效，但个体异质性不可识别；本项目因此采用平均效果驱动的 ROI 框架，不采用个体级 uplift 排序。可迁移的是检验方法，不是检验结论。**

## 中文（约 400 字）

**第一，干预整体有效。** Hillstrom 真实 A/B 的转化率从对照组 {c.ctrl_rate:.2%} 升到处理组 {c.treat_rate:.2%}，绝对提升 **+{c.abs_diff*100:.2f}pp**、相对提升 **+{c.rel_lift:.1%}**；两比例 z = **{c.z:.2f}**（p < 0.001），Newcombe 95% CI 为 [+{c.ci_lo*100:.2f}pp, +{c.ci_hi*100:.2f}pp]，不含 0。平均效果证据充分——"邮件营销有没有用"这个问题有明确答案：有用。

**第二，个体异质性不可识别。** 在同一 holdout、同一 T-learner 家族上重测 visit（基准率 {overall['visit']:.2%}、事件 {overall_events['visit']:,}）、conversion（{overall['conversion']:.2%}、{overall_events['conversion']:,}）、spend，Qini 分别为 0.018 / 0.092 / 0.026，1,000 次 bootstrap 的 95% CI 全部含 0。事件数多约 16 倍的 visit，Qini 反而更低（0.018 < 0.092）。所以瓶颈是**信号强度**，不是样本量：现有特征不足以稳定回答"谁更值得触达"。我们按事先写死的规则停在这里，没有继续换目标试到显著——那叫 p-hacking，不叫发现。（括号内基准率与事件数为全样本 n=64,000 口径；Qini 在 30% holdout 上计算，holdout 口径见 `uplift_report.md` 第 11 节，故有 0.90% 与 0.91% 的舍入差异。）

**第三，外部学到的响应方向与本客群假设相反。** 只用 Hillstrom 结构迁移到 UCI 的秩相关为 ρ_conversion = −0.153、ρ_visit = −0.080：外部信号倾向把高流失、低客单客户排在前面，而本模拟器假设的高价值对象是中风险、高客单。方向冲突意味着不能把结论直接搬到另一个客群。

因此本项目采用**平均效果驱动**的 ROI 框架：把 response_cap 当假设参数，用 Hillstrom 真实效应给它定界，并扫描"参数落在哪个区间结论才翻转"（见 `roi_report.md` 第 8 节）。不采用个体级 uplift 排序。**可迁移的是这套检验方法——整体效应 → 异质性 → 方向一致性 → 阈值扫描；不是任何一条来自别的客群的结论。**

## English (5 paragraphs)

**1. The treatment worked on average.** In the Hillstrom randomized email experiment (n = {len(hill):,}; {int(c.treat_n):,} treated, {int(c.ctrl_n):,} control), conversion rose from {c.ctrl_rate:.2%} to {c.treat_rate:.2%}: an absolute {c.abs_diff*100:.2f} percentage-point gain and a {c.rel_lift:.1%} relative lift. The pooled two-proportion z statistic is {c.z:.2f} (p < 0.001) and the Newcombe 95% confidence interval for the difference is [+{c.ci_lo*100:.2f}pp, +{c.ci_hi*100:.2f}pp], excluding zero. The average causal effect is not in doubt.

**2. Who responds is not identifiable.** Re-testing visit, conversion and spend on the same holdout with the same T-learner family produced Qini coefficients of 0.018, 0.092 and 0.026, and all three 1,000-draw bootstrap 95% intervals include zero. Visit has roughly 16 times more positive events than conversion ({overall_events['visit']:,} vs {overall_events['conversion']:,}) yet a *lower* Qini, so the obstacle is signal strength rather than statistical power. With the available features we cannot reliably rank customers by incremental response. We stopped at the pre-registered rule instead of switching targets until one turned significant — that would be p-hacking, not discovery. (Rates and event counts in parentheses are full-sample, n = 64,000; Qini is computed on the 30% holdout, so it rounds to 0.91% rather than 0.90% there — see section 11 of `uplift_report.md`.)

**3. The externally learned direction conflicts with our local assumption.** Mapping only the Hillstrom structure onto UCI yields rank correlations of −0.153 (conversion) and −0.080 (visit). The external signal favours high-churn, low-value customers, while the simulator's assumed persuadability peaks at mid-risk, high-value customers. A direction reversal across customer bases is a substantive warning against transporting a conclusion.

**4. The decision framework follows from those three facts.** Because the average effect is real but heterogeneity is not, we adopt an average-effect-driven ROI framework rather than an individual-level uplift ranking. The response cap remains an explicit assumption, but its plausible range is now bounded by the real external effect and stress-tested for the interval in which the decision changes (see `roi_report.md`, section 8). This is more decision-relevant than defending any single point estimate.

**5. What transfers is the method, not the verdict.** The reusable contribution is the test sequence — establish the overall effect, test heterogeneity, check directional consistency, then scan the decision threshold. The specific conclusion ("uplift-first beats no investment") does not transfer between customer bases; it has to be re-tested with a local experiment. We report the negative result rather than tuning targets until one becomes significant.
"""
APPENDIX.write_text(appendix, encoding="utf-8")

# pointer at the opening of section 11 (idempotent)
text = UPLIFT_REPORT.read_text(encoding="utf-8")
pointer = ("> **对外表述请以 `uplift_appendix.md`（中英双语）为准**：本节是统计细节；"
           "「整体效应显著 + 异质性不可识别 + 外部方向相反」三句话结论与该附录一致。")
if pointer not in text:
    anchor = "## 11. 多目标重测（同一 holdout、同一 T-learner 家族）"
    text = text.replace(anchor, anchor + "\n\n" + pointer, 1)
    UPLIFT_REPORT.write_text(text, encoding="utf-8")

# ---------------------------------------------------------------- B4: figure
x = np.log10(np.array(GRID))
fig, ax = plt.subplots(figsize=(9, 5.6))
for s in STRATEGIES:
    ax.plot(x, scan[s], marker="o", lw=2, color=COLORS[s],
            label=f"{s} (budget GBP {BASE_BUDGET:,})")
ax.axhline(0, color="black", lw=1.2, ls="--", label="no investment (profit = 0)")
ax.axvline(np.log10(breakeven), color="#999999", lw=1.2,
           label=f"uplift-first breakeven cap ≈ {breakeven:.3f}")
for cap, label in [(absolute_mapped, "Hillstrom absolute"),
                   (path_mapped, "conversion path")]:
    ax.axvline(np.log10(cap), color="#54A24B", lw=1, ls=":", alpha=0.8,
               label="Hillstrom absolute / conversion path" if cap == absolute_mapped else None)
ax.axvline(np.log10(min(relative_mapped, 0.44)), color="#F58518", lw=1, ls=":", alpha=0.9,
           label="Hillstrom relative (upper anchor)")
ax.set_xticks(x)
ax.set_xticklabels([f"{g:.3f}" for g in GRID], rotation=30)
ax.set_xlabel("response_cap (log scale, ASSUMPTION bounded by Hillstrom)")
ax.set_ylabel(f"Incremental profit at GBP {BASE_BUDGET:,} budget")
ax.set_title("Response-parameter robustness: where does uplift-first beat no investment?")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG, dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- B4: roi_report section 8
scan_lines = "\n".join(
    f"| {r.response_cap:.3f} | {r.A_all:+,.0f} | {r.B_high_risk:+,.0f} | {r.C_uplift_first:+,.0f} | {r.C_opt_budget:,} |"
    for r in scan.itertuples()
)
new_section = f"""## 8. 响应参数的稳健区间（Hillstrom 真实效应锚定）

> 本节由 `notebooks/10_response_cap_anchor.py` 生成。脚本**不导入** 06（其模块顶层会重写报告），
> 而是逐字复刻 06 的客户表与模拟器，并用 `C@cap=0.12, £5,000 = 6,498.65`、`£8,000 = 6,838` 两个断言防漂移。
> `response_cap` **仍是 ASSUMPTION**；这里改变的是它的**取值区间**，不是把它伪装成估计值。

### 8.1 Hillstrom 整体真实效应（B1）

| 目标 | 对照组 | 处理组 | 绝对差 | 相对差 | pooled z | Newcombe 95% CI |
|---|---:|---:|---:|---:|---:|---|
| conversion | {c.ctrl_rate:.2%} ({int(c.ctrl_k)}/{int(c.ctrl_n)}) | {c.treat_rate:.2%} ({int(c.treat_k)}/{int(c.treat_n)}) | +{c.abs_diff*100:.2f}pp | +{c.rel_lift:.1%} | {c.z:.2f} | [+{c.ci_lo*100:.2f}pp, +{c.ci_hi*100:.2f}pp] |
| visit | {v.ctrl_rate:.2%} ({int(v.ctrl_k)}/{int(v.ctrl_n)}) | {v.treat_rate:.2%} ({int(v.treat_k)}/{int(v.treat_n)}) | +{v.abs_diff*100:.2f}pp | +{v.rel_lift:.1%} | {v.z:.2f} | [+{v.ci_lo*100:.2f}pp, +{v.ci_hi*100:.2f}pp] |

简报里"相对 +88%、z≈7"是按四舍五入的 0.57%/1.07% 估的；**以原始计数计算是 +{c.rel_lift:.1%}、z={c.z:.2f}**，两者都极显著，报告一律用精确值。

### 8.2 三种换算口径，逐个判断能不能用（B2）

| 口径 | 算法 | 映射到 UCI | 判断 |
|---|---|---:|---|
| 相对提升法 | {c.rel_lift:.4f} × UCI 留存基线 {1-UCI_CHURN_BASE:.3f} | {relative_mapped:.3f} | **不可行**：留存从 {1-UCI_CHURN_BASE:.1%} 推到约 {1-UCI_CHURN_BASE+relative_mapped:.0%} |
| 绝对提升法 | 直接取 Hillstrom 转化绝对差 | {absolute_mapped:.3f} | **过于保守**：比当前 0.12 小约 {0.12/absolute_mapped:.0f} 倍 |
| 转化路径法 | 邮件→visit 提升 {visit_lift:.4f} × visit→conversion {conv_given_visit:.4f} | {path_mapped:.3f} | **口径最接近**，但仍须假设 visit→复购的折算，不能直接落地 |

三种口径差约 {relative_mapped/path_mapped:.0f} 倍（{path_mapped:.4f} vs {relative_mapped:.3f}）——**绝对/相对效果不能跨场景搬运**。因此 `response_cap` 保持 ASSUMPTION，但取值区间改为由 Hillstrom 锚定的 **[0.005, 0.44]**（下界取绝对提升法量级，上界取相对提升法量级），并在该区间内做稳健性扫描。

### 8.3 稳健性扫描：三策略 × 最优预算（B3/B4）

固定既有最优预算 **GBP {BASE_BUDGET:,}**（06 第 4 节）；"不投入"定义为利润 = 0。最后一列是每个 cap 下**重算**的 C 最优预算，仅供参照——主扫描刻意固定预算，只让 `response_cap` 变化。

| response_cap | A 利润 | B 利润 | C 利润 | C 重算最优预算 |
|---:|---:|---:|---:|---:|
{scan_lines}

![响应参数稳健性](figures/response_cap_robustness.png)

**口径说明**：第 2 节 tornado 表里的 `response_cap` 扫描区间仍是 06 生成时的 [0.01, 0.25]，其 impact 值与图也由该区间算出；本批**没有重跑 06**（会覆盖新增章节与交叉引用），锚定后的 [0.005, 0.44] 只用于本节独立扫描。两者不冲突：tornado 回答"哪个参数敏感"，本节回答"参数在什么范围结论翻转"。

**一句话结论**：在当前成本结构下，`response_cap` **≥ {breakeven:.4f}** 时"uplift 优先"才优于不投入（利润 > 0），否则不投入更优；该阈值**低于** Hillstrom 锚定上界 0.44（因此上界区间内结论成立），但**高于**绝对提升法 {absolute_mapped:.4f} 与转化路径法 {path_mapped:.4f} 两个下界（因此按这两个口径不应投入）。

**这比"我的参数是多少"更有价值**：真正该问的是"参数在多大范围内结论不变"。锚定区间跨过翻转点，说明结论对 `response_cap` 的假设敏感——扩量前要么拿本客群的真实实验定住这个参数，要么按保守口径不投入。注意 C 的重算最优预算随 cap 从 {scan.C_opt_budget.iloc[0]:,} 上升到 {scan.C_opt_budget.iloc[-1]:,} GBP，固定 8,000 的扫描不是为了找每个 cap 的最优，而是为了隔离单一变量。
"""
roi = ROI_REPORT.read_text(encoding="utf-8")
ROI_MARK = "## 8. 响应参数的稳健区间"
if ROI_MARK in roi:
    roi = roi[:roi.index(ROI_MARK)].rstrip() + "\n\n" + new_section
else:
    roi = roi.rstrip() + "\n\n" + new_section + "\n"
ROI_REPORT.write_text(roi, encoding="utf-8")

# roi_parameters.md: update the documented range/basis for response_cap (idempotent)
if PARAMS_DOC.exists():
    ptext = PARAMS_DOC.read_text(encoding="utf-8")
    ptext = re.sub(
        r"^\| response_cap \|.*$",
        "| response_cap | 0.12 | prob | ASSUMPTION / 外部锚定 | Hillstrom 真实效应锚定区间 [0.005, 0.44]；0.12 为区间内演示点，见 `uplift_appendix.md` | 0.005 – 0.44 |",
        ptext, flags=re.M)
    PARAMS_DOC.write_text(ptext, encoding="utf-8")

print("B1 EFFECT:", " | ".join(
    f"{r.target}: {r.ctrl_rate:.4%}->{r.treat_rate:.4%} abs {r.abs_diff*100:+.2f}pp rel {r.rel_lift:+.1%} z {r.z:.2f} CI [{r.ci_lo*100:+.2f},{r.ci_hi*100:+.2f}]pp"
    for r in eff.itertuples()))
print(f"B2 LENSES: relative={relative_mapped:.4f} absolute={absolute_mapped:.5f} path={path_mapped:.5f}")
print(f"B3 BREAKEVEN cap={breakeven:.5f} at budget {BASE_BUDGET:,}")
print("B3 SCAN:", " | ".join(f"{r.response_cap:.3f}: C {r.C_uplift_first:+,.0f}" for r in scan.itertuples()))
print(f"WROTE {APPENDIX.name}, {FIG.name}, roi_report.md §8, roi_parameters.md, uplift_report.md pointer, 2 parquet")
