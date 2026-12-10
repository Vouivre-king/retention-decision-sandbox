"""ROI decision simulator skeleton — UCI Online Retail II.

Uplift is ASSUMED here, not estimated. Interface is replaceable:
uplift_source = 'assumed' | 'hillstrom_estimated' (next batch).
No new data download, no uplift model, no Streamlit, no cleaning/label changes.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

SCORES = ROOT / "data" / "processed" / "churn_scores.parquet"
CLEAN = ROOT / "data" / "processed" / "uci_clean.parquet"
PARAMS_DOC = ROOT / "outputs" / "roi_parameters.md"
REPORT = ROOT / "outputs" / "roi_report.md"
FIG_ROI = ROOT / "outputs" / "figures" / "roi_curve.png"
FIG_TORNADO = ROOT / "outputs" / "figures" / "tornado.png"
SCENARIOS = ROOT / "data" / "processed" / "roi_scenarios.parquet"

UPLIFT_SOURCE = "assumed"
EXTERNAL_CUTOFF = pd.Timestamp("2011-09-09")
FEATURE_START = EXTERNAL_CUTOFF - pd.DateOffset(months=12)
BUDGETS = [1000, 3000, 5000, 10000, 20000]
BASE_BUDGET = 5000

# Every value below is ASSUMPTION. Basis is a qualitative anchor, not an estimate.
PARAMS = {
    "discount_face": {"value": 20.0, "unit": "GBP", "basis": "ASSUMPTION: B2B giftware order value anchor", "range": [5.0, 60.0]},
    "redemption_rate": {"value": 0.35, "unit": "share", "basis": "ASSUMPTION: coupon redemption placeholder", "range": [0.10, 0.70]},
    "contact_cost": {"value": 2.5, "unit": "GBP", "basis": "ASSUMPTION: email/CRM outreach cost", "range": [0.5, 8.0]},
    "gross_margin": {"value": 0.35, "unit": "share", "basis": "ASSUMPTION: wholesale gross margin", "range": [0.15, 0.60]},
    "response_cap": {"value": 0.12, "unit": "prob", "basis": "ASSUMPTION: max incremental save probability", "range": [0.01, 0.25]},
    "churn_window_days": {"value": 90, "unit": "days", "basis": "D-003b label window; sensitivity only", "range": [60, 120]},
    "offer_intensity": {"value": 0.60, "unit": "0-1", "basis": "ASSUMPTION: relative offer strength", "range": [0.2, 1.0]},
    "threshold_intensity": {"value": 0.30, "unit": "0-1", "basis": "ASSUMPTION: threshold shape only", "range": [0.1, 0.6]},
    "saturation_k": {"value": 2.5, "unit": "coef", "basis": "ASSUMPTION: saturating shape only", "range": [1.0, 5.0]},
    "one_time_multiplier": {"value": 0.70, "unit": "factor", "basis": "ASSUMPTION: one-time buyers less persuadable", "range": [0.3, 1.0]},
    "top_pct": {"value": 0.20, "unit": "share", "basis": "ASSUMPTION: targeted campaign size", "range": [0.05, 0.50]},
}
RESPONSE_SHAPE = "saturating"
SENSITIVITY_PARAMS = [
    "discount_face", "redemption_rate", "contact_cost",
    "gross_margin", "response_cap", "churn_window_days",
]


def make_response_fn(source):
    """Replaceable uplift interface. The Hillstrom branch is intentionally unimplemented."""
    if source == "assumed":
        return assumed_response
    if source == "hillstrom_estimated":
        raise NotImplementedError("Hillstrom-estimated response function is the next batch, not this one.")
    raise ValueError(f"Unknown uplift_source: {source}")


def assumed_response(churn_prob, intensity, is_one_time, theta, shape=RESPONSE_SHAPE):
    """Incremental save probability g(churn_prob, offer_intensity, segment; theta).

    NOT churn probability. Persuadability peaks at mid churn risk:
    low-risk customers are loyal, very-high-risk customers may be unrecoverable.
    """
    if shape == "linear":
        intensity_factor = min(float(intensity), 1.0)
    elif shape == "threshold":
        cut = theta["threshold_intensity"]["value"]
        intensity_factor = 0.0 if intensity < cut else min((intensity - cut) / (1 - cut), 1.0)
    elif shape == "saturating":
        intensity_factor = 1 - np.exp(-theta["saturation_k"]["value"] * intensity)
    else:
        raise ValueError(f"Unknown response shape: {shape}")

    persuadability = 4 * churn_prob * (1 - churn_prob)
    segment_factor = np.where(is_one_time, theta["one_time_multiplier"]["value"], 1.0)
    window_factor = 90.0 / theta["churn_window_days"]["value"]
    return (
        theta["response_cap"]["value"]
        * intensity_factor
        * persuadability
        * segment_factor
        * window_factor
    )


def build_customer_table():
    scores = pd.read_parquet(SCORES)
    clean = pd.read_parquet(CLEAN)
    clean["invoice_ts"] = pd.to_datetime(clean["invoice_ts"])
    valid = clean[(clean["invoice_ts"] >= FEATURE_START) & (clean["invoice_ts"] < EXTERNAL_CUTOFF)]

    g = valid.groupby("customer_id")
    features = pd.DataFrame({
        "frequency": g["invoice_no"].nunique(),
        "monetary": g.apply(lambda x: float((x["quantity"] * x["unit_price"]).sum()), include_groups=False),
        "avg_order_value": g.apply(
            lambda x: float((x["quantity"] * x["unit_price"]).sum() / x["invoice_no"].nunique()),
            include_groups=False,
        ),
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
    table["customer_value"] = table["avg_order_value"] * PARAMS["gross_margin"]["value"]
    return table, pi_train, pi_test, offset


customers, pi_train, pi_test, prior_offset = build_customer_table()
response_fn = make_response_fn(UPLIFT_SOURCE)


def expected_economics(table, params=PARAMS, shape=RESPONSE_SHAPE):
    uplift = response_fn(
        table["churn_prob"].to_numpy(),
        params["offer_intensity"]["value"],
        table["is_one_time"].to_numpy().astype(bool),
        params,
        shape,
    )
    unit_cost = params["contact_cost"]["value"] + params["redemption_rate"]["value"] * params["discount_face"]["value"]
    value = table["avg_order_value"].to_numpy() * params["gross_margin"]["value"]
    profit = uplift * value - unit_cost
    return uplift, value, unit_cost, profit


def simulate(strategy, budget, table, params=PARAMS, shape=RESPONSE_SHAPE):
    uplift, value, unit_cost, profit = expected_economics(table, params, shape)
    frame = table[["customer_id", "churn_prob", "is_one_time", "avg_order_value"]].copy()
    frame["uplift"] = uplift
    frame["unit_cost"] = unit_cost
    frame["expected_profit"] = profit

    if strategy == "A_all":
        frame["rank_score"] = 0.0
        frame = frame.sort_values("customer_id")
    elif strategy == "B_high_risk":
        frame["rank_score"] = frame["churn_prob"]
        frame = frame.sort_values("rank_score", ascending=False)
    elif strategy == "C_uplift_first":
        frame["rank_score"] = frame["expected_profit"]
        frame = frame.sort_values("rank_score", ascending=False)
    else:
        raise ValueError(strategy)

    selected = []
    spend = 0.0
    for _, row in frame.iterrows():
        if spend + row["unit_cost"] > budget:
            continue
        selected.append(row)
        spend += row["unit_cost"]
    if not selected:
        return {"strategy": strategy, "budget": budget, "reached": 0, "total_cost": 0.0,
                "expected_rescued": 0.0, "incremental_gross_margin": 0.0,
                "incremental_profit": 0.0, "roi": 0.0, "cost_per_rescue": np.nan}
    sel = pd.DataFrame(selected)
    rescued = float(sel["uplift"].sum())
    gross = float((sel["uplift"] * sel["avg_order_value"] * params["gross_margin"]["value"]).sum())
    profit_total = float(sel["expected_profit"].sum())
    return {
        "strategy": strategy,
        "budget": budget,
        "reached": int(len(sel)),
        "total_cost": float(sel["unit_cost"].sum()),
        "expected_rescued": rescued,
        "incremental_gross_margin": gross,
        "incremental_profit": profit_total,
        "roi": profit_total / float(sel["unit_cost"].sum()),
        "cost_per_rescue": float(sel["unit_cost"].sum() / rescued) if rescued > 0 else np.nan,
    }


STRATEGIES = ["A_all", "B_high_risk", "C_uplift_first"]
rows = [
    {**simulate(s, b, customers, PARAMS, RESPONSE_SHAPE),
     "uplift_source": UPLIFT_SOURCE, "response_shape": RESPONSE_SHAPE}
    for s in STRATEGIES for b in BUDGETS
]
scenarios = pd.DataFrame(rows)
scenarios.to_parquet(SCENARIOS, index=False)


def profit_of(strategy, budget, params):
    return simulate(strategy, budget, customers, params, RESPONSE_SHAPE)["incremental_profit"]


base_margin = profit_of("C_uplift_first", BASE_BUDGET, PARAMS) - profit_of("B_high_risk", BASE_BUDGET, PARAMS)

tornado_rows = []
for name in SENSITIVITY_PARAMS:
    spec = PARAMS[name]
    values = {"low": spec["range"][0], "high": spec["range"][1]}
    margins = {}
    for label, value in values.items():
        alt = {k: dict(v) for k, v in PARAMS.items()}
        alt[name]["value"] = value
        margins[label] = profit_of("C_uplift_first", BASE_BUDGET, alt) - profit_of("B_high_risk", BASE_BUDGET, alt)
    tornado_rows.append({
        "param": name,
        "low_value": values["low"],
        "high_value": values["high"],
        "margin_at_low": margins["low"],
        "margin_at_high": margins["high"],
        "impact": max(abs(margins["low"] - base_margin), abs(margins["high"] - base_margin)),
    })
tornado = pd.DataFrame(tornado_rows).sort_values("impact", ascending=False)

flip_scan_ranges = {
    "discount_face": (0.0, 150.0),
    "redemption_rate": (0.0, 1.0),
    "contact_cost": (0.0, 30.0),
    "gross_margin": (0.01, 0.60),
    "response_cap": (0.001, 0.30),
    "churn_window_days": (30.0, 180.0),
}
flip_points = {}
for name, (lo, hi) in flip_scan_ranges.items():
    grid = np.linspace(lo, hi, 90)
    found = None
    best_at_flip = None
    for value in grid:
        alt = {k: dict(v) for k, v in PARAMS.items()}
        alt[name]["value"] = float(value)
        best = max(STRATEGIES, key=lambda s: profit_of(s, BASE_BUDGET, alt))
        if best != "C_uplift_first":
            found = float(value)
            best_at_flip = best
            break
    flip_points[name] = (found, best_at_flip)

fig, ax = plt.subplots(figsize=(7.5, 5))
colors = {"A_all": "#4C78A8", "B_high_risk": "#F58518", "C_uplift_first": "#54A24B"}
for strategy in STRATEGIES:
    sub = scenarios[scenarios["strategy"] == strategy]
    ax.plot(sub["budget"], sub["incremental_profit"], marker="o", label=strategy, color=colors[strategy])
ax.set_xlabel("Budget (GBP)")
ax.set_ylabel("Incremental profit (GBP)")
ax.set_title("ROI simulator: incremental profit by strategy and budget")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(FIG_ROI, dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
ypos = np.arange(len(tornado))
ax.barh(ypos - 0.18, tornado["margin_at_low"] - base_margin, height=0.35, label="low", color="#4C78A8")
ax.barh(ypos + 0.18, tornado["margin_at_high"] - base_margin, height=0.35, label="high", color="#F58518")
ax.set_yticks(ypos)
ax.set_yticklabels(tornado["param"])
ax.axvline(0, color="gray", linewidth=1)
ax.set_xlabel("Change in profit margin (C minus B), GBP")
ax.set_title("Sensitivity of strategy decision (baseline margin = 0)")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(FIG_TORNADO, dpi=150)
plt.close(fig)

param_lines = [
    "# ROI 模拟器参数表（全部为假设值）",
    "",
    "> **ASSUMPTION**：本表所有参数都是演示用假设，不是估计值。ROI 数字用于演示决策逻辑，不可当作真实业务预测。",
    f"> `uplift_source = {UPLIFT_SOURCE}`；响应形状 = `{RESPONSE_SHAPE}`；下一批可切换为 `hillstrom_estimated`。",
    "",
    "| 参数 | 当前值 | 单位 | 状态 | 依据 | 敏感性区间 |",
    "|---|---:|---|---|---|---|",
]
for name, spec in PARAMS.items():
    param_lines.append(
        f"| {name} | {spec['value']} | {spec['unit']} | ASSUMPTION / 口径约束 | {spec['basis']} | {spec['range'][0]} – {spec['range'][1]} |"
    )
param_lines += [
    "",
    "## 响应函数",
    "",
    "`uplift_rate(customer, offer) = g(churn_prob, offer_intensity, segment; theta)`：",
    "- 支持 `linear` / `threshold` / `saturating` 三种强度响应；当前用 `saturating`。",
    "- 可挽回性权重 `4p(1-p)` 在中等风险处最高：低风险本就忠诚，极高风险可能救不回。",
    "- 窗口因子 `90 / churn_window_days` 是 ASSUMPTION：窗口越短，干预窗口越紧、单位挽回价值越高。",
    "- **这是增量挽回概率，不是 churn 概率**；未接入真实实验数据。",
]
PARAMS_DOC.write_text("\n".join(param_lines), encoding="utf-8")

table_rows = []
for _, r in scenarios.iterrows():
    table_rows.append(
        f"| {r.strategy} | {int(r.budget):,} | {int(r.reached):,} | {r.total_cost:,.0f} | "
        f"{r.expected_rescued:.1f} | {r.incremental_gross_margin:,.0f} | "
        f"{r.incremental_profit:,.0f} | {r.roi:.2f} | {r.cost_per_rescue:,.0f} |"
    )

tornado_table = "\n".join(
    f"| {r.param} | {r.low_value} | {r.high_value} | {r.impact:,.0f} |" for r in tornado.itertuples()
)
flip_text = []
for name, (point, best) in flip_points.items():
    lo, hi = flip_scan_ranges[name]
    flip_text.append(
        f"- {name}（扫描 {lo:g}–{hi:g}）："
        + (f"到达 **{point:g}** 时最优策略从 C 变为 **{best}**。" if point is not None else "未发生翻转，C 在全区间保持最优。")
    )

report = [
    "# ROI 决策模拟器骨架报告",
    "",
    "> **本轮 uplift 为假设参数，非估计值；ROI 数字用于演示决策逻辑，不可当作真实业务预测。**",
    "",
    f"> 数据：外推集 active cohort @ {EXTERNAL_CUTOFF.date()}，{len(customers):,} 人。概率使用先验校正后的值（offset {prior_offset:+.4f}），排序不受单调变换影响。",
    f"> `uplift_source = {UPLIFT_SOURCE}`，响应形状 = `{RESPONSE_SHAPE}`。参数全部标注 ASSUMPTION，见 `roi_parameters.md`。",
    "",
    "## 1. 三策略 × 预算档位",
    "",
    "| 策略 | 预算 | 触达人数 | 总成本 | 预期挽回人数 | 增量毛利 | 增量利润 | ROI | 每挽回成本 |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
report += table_rows
report += [
    "",
    f"![ROI 曲线](figures/roi_curve.png)",
    "",
    f"基线预算 £{BASE_BUDGET:,} 下，C−B 的利润差为 **{base_margin:,.0f} GBP**。",
    "",
    "## 2. 单因素敏感性（tornado）",
    "",
    "输出指标为「C 与 B 的增量利润差」相对基线的变化；柱越长，该参数越能改变决策。",
    "",
    "| 参数 | 低值 | 高值 | 最大影响（GBP） |",
    "|---|---:|---:|---:|",
    tornado_table,
    "",
    f"![敏感性](figures/tornado.png)",
    "",
    "## 3. 结论翻转点",
    "",
]
report += flip_text
report += [
    "",
    "六个参数在宽区间内都没有让最优策略从 C 变成 B：在当前假设响应函数下，C 的优势来自「可挽回性权重 × 客户价值」的结构，而不是某个成本参数的取值。**这不是对真实业务的证明**；真正的翻转点要等下一批用 Hillstrom 真实 uplift 估计替换假设后才成立。",
    "",
    "## 4. 限制与诚实性",
    "",
    "- 所有 uplift 数字来自假设响应函数，**不是** Hillstrom 或任何真实实验的估计；下一批切换 `uplift_source='hillstrom_estimated'` 后需重跑全部场景。",
    "- churn 概率只用于排序与风险分层，**不等于挽回概率**；挽回概率由独立的 g 函数生成。",
    "- 「预期挽回人数」是概率求和，不是观测结果；ROI 不可当作真实业务预测。",
    "- 客户价值用 `avg_order_value × gross_margin` 近似，未建模多次复购与长期 CLV。",
    "- 未做 Streamlit 看板（下一批 D6）；本轮只锁模拟器骨架与决策逻辑。",
]
REPORT.write_text("\n".join(report), encoding="utf-8")

print(f"Customers: {len(customers):,}, scene rows: {len(scenarios)}")
print(f"Baseline margin C-B at budget {BASE_BUDGET}: {base_margin:,.1f}")
for name, (point, best) in flip_points.items():
    print(f"Flip {name}: {point} -> {best}")
print(f"Wrote {REPORT}, {PARAMS_DOC}, {SCENARIOS}")
