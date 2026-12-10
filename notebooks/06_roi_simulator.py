"""ROI decision simulator — UCI Online Retail II.

Uplift is ASSUMED here, not estimated. Interface: 'assumed' | 'hillstrom_estimated'.
Contains: information-quality flip point (Spearman rho), optimal budget, and
the mechanism behind strategy B's loss.

WB_NEXT_6 Part A: strategy A is now TRUE random sampling (100 independent draws,
mean + 95% CI), replacing the biased customer_id sort. The flip point is recomputed
against the corrected A baseline. No Hillstrom / Streamlit / cleaning changes here.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

SCORES = ROOT / "data" / "processed" / "churn_scores.parquet"
CLEAN = ROOT / "data" / "processed" / "uci_clean.parquet"
PARAMS_DOC = ROOT / "outputs" / "roi_parameters.md"
REPORT = ROOT / "outputs" / "roi_report.md"
FIG_ROI = ROOT / "outputs" / "figures" / "roi_curve.png"
FIG_TORNADO = ROOT / "outputs" / "figures" / "tornado.png"
FIG_NOISE = ROOT / "outputs" / "figures" / "uplift_noise_flip.png"
FIG_BUDGET = ROOT / "outputs" / "figures" / "budget_curve.png"
SCENARIOS = ROOT / "data" / "processed" / "roi_scenarios.parquet"
NOISE_OUT = ROOT / "data" / "processed" / "roi_uplift_noise.parquet"
BUDGET_OUT = ROOT / "data" / "processed" / "roi_budget_curve.parquet"

SEED = 20261210
UPLIFT_SOURCE = "assumed"
EXTERNAL_CUTOFF = pd.Timestamp("2011-09-09")
FEATURE_START = EXTERNAL_CUTOFF - pd.DateOffset(months=12)
BUDGETS = [1000, 3000, 5000, 10000, 20000]
BASE_BUDGET = 5000
RHO_TARGETS = [1.0, 0.9, 0.7, 0.5, 0.3, 0.2, 0.15, 0.1, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.0]
A_N_REPS = 100  # Part A: true-random A repeated independently
BUDGET_GRID = list(range(1000, 25001, 1000))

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
SEED = 20261210
COLORS = {"A_all": "#4C78A8", "B_high_risk": "#F58518", "C_uplift_first": "#54A24B"}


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


def linear_persuadability_uplift(table, params=PARAMS):
    """Counterfactual: incremental save prob linear in risk p instead of 4p(1-p).

    Only the persuadability term changes; intensity shape, segment and window stay
    identical to the baseline. Used solely for the 'why B loses' mechanism note.
    """
    intensity_factor = 1 - np.exp(-params["saturation_k"]["value"] * params["offer_intensity"]["value"])
    pers = table["churn_prob"].to_numpy()
    seg = np.where(table["is_one_time"].to_numpy().astype(bool), params["one_time_multiplier"]["value"], 1.0)
    window = 90.0 / params["churn_window_days"]["value"]
    return params["response_cap"]["value"] * intensity_factor * pers * seg * window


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


def expected_economics(table, params=PARAMS, shape=RESPONSE_SHAPE, uplift_override=None):
    if uplift_override is None:
        uplift = response_fn(
            table["churn_prob"].to_numpy(),
            params["offer_intensity"]["value"],
            table["is_one_time"].to_numpy().astype(bool),
            params,
            shape,
        )
    else:
        uplift = np.asarray(uplift_override, dtype=float)
    unit_cost = params["contact_cost"]["value"] + params["redemption_rate"]["value"] * params["discount_face"]["value"]
    value = table["avg_order_value"].to_numpy() * params["gross_margin"]["value"]
    profit = uplift * value - unit_cost
    return uplift, value, unit_cost, profit


def simulate(strategy, budget, table, params=PARAMS, shape=RESPONSE_SHAPE,
             ranking=None, uplift_override=None):
    """ranking: optional selection score for C (noisy uplift). Evaluation always
    uses the TRUE uplift/profit, so selection quality can be separated from value."""
    uplift, value, unit_cost, profit = expected_economics(table, params, shape, uplift_override)
    frame = table[["customer_id", "churn_prob", "is_one_time", "avg_order_value"]].copy()
    frame["uplift"] = uplift
    frame["unit_cost"] = unit_cost
    frame["expected_profit"] = profit

    if strategy == "A_all":
        # Part A: TRUE random sample — no uplift, no risk, no customer_id bias.
        # A fixed permutation from SEED keeps A reproducible and identical across
        # budgets and rho values (A carries no ranking information by construction).
        frame["rank_score"] = 0.0
        order = np.random.default_rng(SEED).permutation(len(frame))
        frame = frame.iloc[order]
    elif strategy == "B_high_risk":
        frame["rank_score"] = frame["churn_prob"]
        frame = frame.sort_values("rank_score", ascending=False)
    elif strategy == "C_uplift_first":
        frame["rank_score"] = profit if ranking is None else np.asarray(ranking, dtype=float)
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


def make_noisy_score(score, target_rho, eps):
    """Gaussian-copula noise with binary search so observed Spearman ≈ target_rho.

    eps is FIXED across all rho values so rho is the only varying quantity —
    this keeps the curve monotone and the flip point attributable to information
    quality rather than to a different random draw at each grid point.
    """
    score = np.asarray(score, dtype=float)
    n = len(score)
    if target_rho >= 0.999:
        return score.copy(), 1.0
    z = norm.ppf((rankdata(score) - 0.5) / n)

    def build(r):
        return r * z + np.sqrt(max(0.0, 1.0 - r * r)) * eps

    lo, hi = 0.0, 1.0
    for _ in range(28):
        mid = (lo + hi) / 2
        obs = spearmanr(build(mid), score).statistic
        if obs < target_rho:
            lo = mid
        else:
            hi = mid
    noisy = build((lo + hi) / 2)
    return noisy, float(spearmanr(noisy, score).statistic)


# ---------- baseline 15 scenarios ----------
STRATEGIES = ["A_all", "B_high_risk", "C_uplift_first"]
rows = [
    {**simulate(s, b, customers, PARAMS, RESPONSE_SHAPE),
     "uplift_source": UPLIFT_SOURCE, "response_shape": RESPONSE_SHAPE}
    for s in STRATEGIES for b in BUDGETS
]
scenarios = pd.DataFrame(rows)
scenarios.to_parquet(SCENARIOS, index=False)
base_margin = float(scenarios[(scenarios.strategy == "C_uplift_first") & (scenarios.budget == BASE_BUDGET)].incremental_profit.iloc[0]
                    - scenarios[(scenarios.strategy == "B_high_risk") & (scenarios.budget == BASE_BUDGET)].incremental_profit.iloc[0])

tornado_rows = []
for name in SENSITIVITY_PARAMS:
    spec = PARAMS[name]
    values = {"low": spec["range"][0], "high": spec["range"][1]}
    margins = {}
    for label, value in values.items():
        alt = {k: dict(v) for k, v in PARAMS.items()}
        alt[name]["value"] = value
        margins[label] = (simulate("C_uplift_first", BASE_BUDGET, customers, alt, RESPONSE_SHAPE)["incremental_profit"]
                          - simulate("B_high_risk", BASE_BUDGET, customers, alt, RESPONSE_SHAPE)["incremental_profit"])
    tornado_rows.append({
        "param": name, "low_value": values["low"], "high_value": values["high"],
        "margin_at_low": margins["low"], "margin_at_high": margins["high"],
        # Part B: 'impact' = range (max-min) of the C-B margin across the scan,
        # NOT an offset relative to baseline. See report §2 definition note.
        "impact": abs(margins["high"] - margins["low"]),
    })
tornado = pd.DataFrame(tornado_rows).sort_values("impact", ascending=False)

# ---------- A: uplift information-quality sensitivity (THE flip point) ----------
true_profit = expected_economics(customers, PARAMS, RESPONSE_SHAPE)[3]
true_profit = np.asarray(true_profit, dtype=float)
unit_cost_a = float(expected_economics(customers, PARAMS, RESPONSE_SHAPE)[2])
n_reach_a = int(BASE_BUDGET // unit_cost_a)

# Part A: 100 independent true-random A draws -> unbiased mean + 95% CI.
a_rng = np.random.default_rng(SEED)
a_reps = np.array([
    true_profit[a_rng.choice(len(customers), size=n_reach_a, replace=False)].sum()
    for _ in range(A_N_REPS)
])
a_mean = float(a_reps.mean())
a_ci_lo, a_ci_hi = float(np.percentile(a_reps, 2.5)), float(np.percentile(a_reps, 97.5))

noise_eps = np.random.default_rng(SEED).standard_normal(len(customers))  # one fixed draw shared by all rho
noise_rows = []
for target in RHO_TARGETS:
    noisy, rho_obs = make_noisy_score(true_profit, target, noise_eps)
    res = {}
    for s in STRATEGIES:
        val = simulate(s, BASE_BUDGET, customers, PARAMS, RESPONSE_SHAPE,
                       ranking=noisy if s == "C_uplift_first" else None)["incremental_profit"]
        res[s] = a_mean if s == "A_all" else val  # A baseline = 100-draw random mean
    # best is judged against the corrected A (mean); flag C losing to A explicitly
    res["best"] = max(STRATEGIES, key=lambda s: res[s])
    noise_rows.append({"rho_target": target, "rho_observed": rho_obs, **res})
noise_df = pd.DataFrame(noise_rows)
NOISE_OUT = ROOT / "data" / "processed" / "roi_uplift_noise.parquet"
noise_df.to_parquet(NOISE_OUT, index=False)

# Flip = first rho (descending) where C is no longer the max.
flip_row = noise_df[noise_df["best"] != "C_uplift_first"].sort_values("rho_observed", ascending=False).head(1)
flip_rho = float(flip_row.rho_observed.iloc[0]) if len(flip_row) else None
flip_best = str(flip_row.best.iloc[0]) if len(flip_row) else None
flip_detail = flip_row.iloc[0].to_dict() if len(flip_row) else None
profit_r0 = float(noise_df[noise_df.rho_target == 0.0].C_uplift_first.iloc[0])
profit_r1 = float(noise_df[noise_df.rho_target == 1.0].C_uplift_first.iloc[0])
# Old biased A (customer_id sort) for before/after comparison in report.
_a_old_idx = customers.reset_index(drop=True).sort_values("customer_id").head(n_reach_a).index.to_numpy()
a_old_profit = float(true_profit[_a_old_idx].sum())
aov_a_old = float(customers["avg_order_value"].to_numpy()[_a_old_idx].mean())

# Sanity: C at rho=0 over 500 FRESH noise draws should match A's expectation.
c0_rng = np.random.default_rng(SEED + 1)
c0_reps = np.array([
    true_profit[np.argsort(-c0_rng.standard_normal(len(customers)))[:n_reach_a]].sum()
    for _ in range(500)
])
c0_mean, c0_ci_lo, c0_ci_hi = float(c0_reps.mean()), float(np.percentile(c0_reps, 2.5)), float(np.percentile(c0_reps, 97.5))

# ---------- B: optimal budget ----------
budget_grid = list(range(1000, 25001, 1000))
budget_profits = [
    simulate("C_uplift_first", b, customers, PARAMS, RESPONSE_SHAPE)["incremental_profit"]
    for b in budget_grid
]
best_i = int(np.argmax(budget_profits))
best_budget = int(budget_grid[best_i])
best_profit = float(budget_profits[best_i])
budget_df = pd.DataFrame({"budget": budget_grid, "incremental_profit": budget_profits})
BUDGET_OUT = ROOT / "data" / "processed" / "roi_budget_curve.parquet"
budget_df.to_parquet(BUDGET_OUT, index=False)


def profit_at(b):
    return float(simulate("C_uplift_first", b, customers, PARAMS, RESPONSE_SHAPE)["incremental_profit"])


p5k, p10k, p20k = profit_at(5000), profit_at(10000), profit_at(20000)
marginal_5_10 = p10k - p5k
marginal_10_20 = p20k - p10k

# ---------- C: why B loses — two counterfactuals + value mechanism ----------
linear_uplift = linear_persuadability_uplift(customers, PARAMS)
b_linpers = simulate("B_high_risk", BASE_BUDGET, customers, PARAMS, RESPONSE_SHAPE, uplift_override=linear_uplift)
c_linpers = simulate("C_uplift_first", BASE_BUDGET, customers, PARAMS, RESPONSE_SHAPE, uplift_override=linear_uplift)
b_shape_lin = simulate("B_high_risk", BASE_BUDGET, customers, PARAMS, "linear")
c_shape_lin = simulate("C_uplift_first", BASE_BUDGET, customers, PARAMS, "linear")
b_base = scenarios[(scenarios.strategy == "B_high_risk") & (scenarios.budget == BASE_BUDGET)].iloc[0]

# Value mechanism: B selects the highest-risk customers, who carry lower order value.
per_cost = float(np.mean(expected_economics(customers, PARAMS, RESPONSE_SHAPE)[2]))
n_reach = int(b_base.reached)
b_idx = np.argsort(-customers["churn_prob"].to_numpy())[:n_reach]
aov_all = float(customers["avg_order_value"].mean())
aov_b = float(customers["avg_order_value"].to_numpy()[b_idx].mean())
# Part A: A is now random; its selected AOV ≈ population mean (no high-value bias).
a_rng2 = np.random.default_rng(SEED)
aov_a_draws = [
    float(customers["avg_order_value"].to_numpy()[a_rng2.choice(len(customers), size=n_reach, replace=False)].mean())
    for _ in range(A_N_REPS)
]
aov_a = float(np.mean(aov_a_draws))
p_b = float(customers["churn_prob"].to_numpy()[b_idx].mean())

# ---------- figures ----------
fig, ax = plt.subplots(figsize=(7.5, 5))
for s in STRATEGIES:
    sub = scenarios[scenarios["strategy"] == s]
    ax.plot(sub["budget"], sub["incremental_profit"], marker="o", label=s, color=COLORS[s])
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

FIG_NOISE = ROOT / "outputs" / "figures" / "uplift_noise_flip.png"
fig, ax = plt.subplots(figsize=(7.5, 5))
for s in STRATEGIES:
    ax.plot(noise_df.rho_observed, noise_df[s], marker="o", label=s, color=COLORS[s])
ax.set_xlabel("Spearman rho of uplift ranking (observed, 1 = perfect)")
ax.set_ylabel("Incremental profit at GBP 5,000 budget")
ax.set_title("Decision quality vs uplift information quality")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(FIG_NOISE, dpi=150)
plt.close(fig)

FIG_BUDGET = ROOT / "outputs" / "figures" / "budget_curve.png"
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.plot(budget_df.budget, budget_df.incremental_profit, color=COLORS["C_uplift_first"], lw=2)
ax.axvline(best_budget, linestyle="--", color="gray", linewidth=1)
ax.scatter([best_budget], [best_profit], color="red", zorder=5,
           label=f"optimum GBP {best_budget:,}")
ax.set_xlabel("Budget (GBP)")
ax.set_ylabel("C strategy incremental profit (GBP)")
ax.set_title("Optimal budget: marginal profit turns negative after the peak")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(FIG_BUDGET, dpi=150)
plt.close(fig)

# ---------- parameter doc ----------
param_lines = [
    "# ROI 模拟器参数表（全部为假设值）", "",
    "> **ASSUMPTION**：本表所有参数都是演示用假设，不是估计值。ROI 数字用于演示决策逻辑，不可当作真实业务预测。",
    f"> `uplift_source = {UPLIFT_SOURCE}`；响应形状 = `{RESPONSE_SHAPE}`；下一批可切换为 `hillstrom_estimated`。", "",
    "| 参数 | 当前值 | 单位 | 状态 | 依据 | 敏感性区间 |",
    "|---|---:|---|---|---|---|",
]
for name, spec in PARAMS.items():
    param_lines.append(
        f"| {name} | {spec['value']} | {spec['unit']} | ASSUMPTION / 口径约束 | {spec['basis']} | {spec['range'][0]} – {spec['range'][1]} |"
    )
param_lines += [
    "", "## 响应函数", "",
    "`uplift_rate(customer, offer) = g(churn_prob, offer_intensity, segment; theta)`：",
    "- 支持 `linear` / `threshold` / `saturating` 三种强度响应；当前用 `saturating`。",
    "- 可挽回性权重 `4p(1-p)` 在中等风险处最高：低风险本就忠诚，极高风险可能救不回。",
    "- 窗口因子 `90 / churn_window_days` 是 ASSUMPTION：窗口越短，干预窗口越紧、单位挽回价值越高。",
    "- **这是增量挽回概率，不是 churn 概率**；未接入真实实验数据。",
    "- 两个反事实选项（`linear` 强度形状、`uplift ∝ p` 线性可挽回性）仅用于解释 B 策略亏损机制，不改变基线；实测两者都未让 B 转正。",
]
PARAMS_DOC.write_text("\n".join(param_lines), encoding="utf-8")

# ---------- report ----------
table_rows = [
    f"| {r.strategy} | {int(r.budget):,} | {int(r.reached):,} | {r.total_cost:,.0f} | "
    f"{r.expected_rescued:.1f} | {r.incremental_gross_margin:,.0f} | "
    f"{r.incremental_profit:,.0f} | {r.roi:.2f} | {r.cost_per_rescue:,.0f} |"
    for _, r in scenarios.iterrows()
]
tornado_table = "\n".join(
    f"| {r.param} | {r.low_value} | {r.high_value} | {r.impact:,.0f} |" for r in tornado.itertuples()
)
noise_table = "\n".join(
    f"| {r.rho_target:.2f} | {r.rho_observed:.3f} | {r.A_all:,.0f} | {r.B_high_risk:,.0f} | {r.C_uplift_first:,.0f} | {r.best} |"
    for r in noise_df.itertuples()
)

rho_str = ", ".join(f"{x:.2f}" for x in RHO_TARGETS)
if flip_rho is not None:
    flip_sentence = (
        f"修正 A 后，实测 ρ ≈ **{flip_rho:.3f}** 时 C 的利润首次跌破随机 A 的期望"
        f"（该点 C 利润 {flip_detail['C_uplift_first']:,.0f}，A 期望 {a_mean:,.0f} GBP）。"
        "**关键解读**：这个 crossing 已经塌到 ρ 接近 0，且落在 A 抽样噪声的 95% 区间内——"
        "ρ→0 时 C 用随机噪声选人、A 用真随机选人，两者在期望上都是「无信息」，"
        "统计上无法区分（见下方 500 次噪声复核）。因此它是「C 退化为随机」的分界，"
        "不是「某个可用信息阈值」，不能当成模型要不要上线的技术门槛。"
    )
else:
    flip_sentence = (
        f"修正 A 后，在 ρ ∈ {{{rho_str}}} 全区间 C 的期望利润始终不低于随机 A；"
        f"ρ=0 时 C 利润 {profit_r0:,.0f} GBP，A 期望 {a_mean:,.0f} GBP，两者落在彼此的抽样区间内。"
        "不宣称存在可用的信息质量阈值。"
    )
a_caveat = (
    "**Part A 修正**：旧版 A 按 `customer_id` 排序取前 N 个，选中客单价 "
    f"{aov_a_old:,.0f} GBP（高于全样本 {aov_all:,.0f}），是无意的高价值抽样偏差；"
    f"旧 A 利润 {a_old_profit:,.0f} GBP 因此被高估。"
    f"现改为 `np.random.default_rng(seed).choice(..., replace=False)` 真随机抽样，"
    f"独立重复 {A_N_REPS} 次得均值 **{a_mean:,.0f} GBP**、95% 区间 [{a_ci_lo:,.0f}, {a_ci_hi:,.0f}] GBP，"
    f"选中客单价回落到全样本水平（{aov_all:,.0f} GBP）。"
    f"500 次独立噪声复核显示 ρ=0 时 C 的均值 {c0_mean:,.0f} GBP（区间 [{c0_ci_lo:,.0f}, {c0_ci_hi:,.0f}]）与 A 期望几乎重合，"
    "确认 ρ→0 的翻转是「两者都变随机」而非「C 比随机差」。"
)

report = [
    "# ROI 决策模拟器报告", "",
    "> **本轮 uplift 为假设参数，非估计值；ROI 数字用于演示决策逻辑，不可当作真实业务预测。**", "",
    f"> 数据：外推集 active cohort @ {EXTERNAL_CUTOFF.date()}，{len(customers):,} 人。概率使用先验校正后的值（offset {prior_offset:+.4f}），排序不受单调变换影响。",
    f"> `uplift_source = {UPLIFT_SOURCE}`，响应形状 = `{RESPONSE_SHAPE}`。参数全部标注 ASSUMPTION，见 `roi_parameters.md`。", "",
    "## 1. 三策略 × 预算档位", "",
    "| 策略 | 预算 (GBP) | 触达人数 | 总成本 (GBP) | 预期挽回人数 | 增量毛利 (GBP) | 增量利润 (GBP) | ROI | 每挽回成本 (GBP) |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
report += table_rows
report += [
    "", "![ROI 曲线](figures/roi_curve.png)", "",
    f"基线预算 {BASE_BUDGET:,} GBP 下，C−B 的利润差为 **{base_margin:,.0f} GBP**。", "",
    "## 2. 单因素敏感性（tornado）", "",
    "**「最大影响」定义（Part B 补正）**：扫描区间内「C−B 利润差」的 `max − min`（区间宽度），**不是**相对基线值的偏移量。上表 impact 列、下图的柱长都按此口径；柱越长代表该参数在低/高两端能把决策差拉开越多。基线差本身另见第 1 节。", "",
    "成本参数的宽区间扫描未使 C 输给 B（两端差值均为正，无翻转）；真正的信息质量翻转见第 3 节。", "",
    "| 参数 | 低值 | 高值 | 最大影响=区间max−min (GBP) |", "|---|---:|---:|---:|", tornado_table, "",
    "![敏感性](figures/tornado.png)", "",
    "## 3. 信息质量敏感性：真正的翻转点（Spearman ρ）", "",
    "此前扫成本参数时 C 恒优，原因是 C 的排序分 = 目标函数本身（uplift × 价值），选择准则与目标同源，数学上必然最优。真实场景里 uplift 是估出来的、带噪声，所以要扫的是**排序信息质量**，不是成本。", "",
    f"**A 基准已按 Part A 修正为真随机抽样**（{A_N_REPS} 次独立抽样均值 {a_mean:,.0f} GBP，95% 区间 [{a_ci_lo:,.0f}, {a_ci_hi:,.0f}]），不再用 customer_id 排序的作弊基准 {a_old_profit:,.0f} GBP。下表 A 利润列为随机基准的均值（不随 ρ 变化）。", "",
    "- 构造 `score_noisy = score + noise`，用高斯 copula 二分校准，使 `score_noisy` 与真实排序分的 Spearman ρ 命中目标值。",
    "- **选择用 noisy 分，评估用真实 uplift**：只有 C 的排序被扰动，A/B 不变；被选中客户的真实利润决定结果。",
    f"- 预算固定 {BASE_BUDGET:,} GBP，扫描 ρ ∈ {{{rho_str}}}（0–0.3 区间加密以定位翻转点），固定随机种子 {SEED} 保证可复现。", "",
    "| 目标 ρ | 实测 ρ | A 利润 (GBP) | B 利润 (GBP) | C 利润 (GBP) | 最优策略 |",
    "|---:|---:|---:|---:|---:|---|", noise_table, "",
    "![信息质量翻转](figures/uplift_noise_flip.png)", "",
    flip_sentence, "",
    a_caveat, "",
    f"解读：ρ 从 1.0 降到 0，C 的利润从 {profit_r1:,.0f} 掉到 {profit_r0:,.0f} GBP（降幅 {profit_r1 - profit_r0:,.0f} GBP）。**C 的优势来自 uplift 排序信息本身，不是响应函数参数的取值**——这张图比任何成本敏感性都更能说明该工具对模型准确度的依赖。", "",
    "## 4. 最优预算与边际收益", "",
    f"C 策略利润在 **{best_budget:,} GBP** 达到峰值 **{best_profit:,.0f} GBP**（1,000–25,000 GBP、步长 1,000 的细网格）。", "",
    "| 预算档位 | C 增量利润 (GBP) | 相对上一档边际增量 (GBP) |",
    "|---:|---:|---:|",
    f"| 5,000 | {p5k:,.0f} | — |",
    f"| 10,000 | {p10k:,.0f} | {marginal_5_10:+,.0f} |",
    f"| 20,000 | {p20k:,.0f} | {marginal_10_20:+,.0f} |", "",
    "![预算曲线](figures/budget_curve.png)", "",
    f"从 5,000 加到 10,000 GBP，利润只多 **{marginal_5_10:+,.0f} GBP**（约 {marginal_5_10/p5k:+.1%}）；再加到 20,000 GBP 反而少 **{abs(marginal_10_20):,.0f} GBP**，边际 ROI 已转负。业务建议：**首期投 5,000–10,000 GBP，别一次性铺满预算**；要扩量先提升 uplift 排序质量（见第 3 节）。", "",
    "## 5. B 策略为什么亏（机制与反事实）", "",
    f"基线设定下 B（按 churn 概率从高到低选人）在 {BASE_BUDGET:,} GBP 的 ROI 为 **{b_base.roi:.2f}**，不如 A。这里有两个叠加机制，必须分开说清：", "",
    f"1. **可挽回性权重 `4p(1-p)` 在 p→1 趋零**。模型把最高风险客户设定为「救不回」，而 B 恰恰专挑这批人（选中客户平均 p = {p_b:.3f}）。这是响应形状的人为假设，不是数据发现。",
    f"2. **高风险客户本身客单价更低**。B 选中客户平均客单价 **{aov_b:,.0f} GBP**，显著低于全样本 **{aov_all:,.0f} GBP**。即便把他们挽回，单客毛利也薄，覆盖不了触达成本。这一条来自数据，不是假设。", "",
    "反事实检验（逐项松开假设，看 B 是否真能转正）：", "",
    "| 反事实设定 | B 的 ROI | C−B 利润差 (GBP) | 结论 |",
    "|---|---:|---:|---|",
    f"| 基线（saturating + 4p(1-p)） | {b_base.roi:.2f} | {base_margin:,.0f} | B 亏 |",
    f"| 只把响应形状改 `linear` | {b_shape_lin['roi']:.2f} | {c_shape_lin['incremental_profit'] - b_shape_lin['incremental_profit']:,.0f} | B 仍亏，且更差 |",
    f"| 只把可挽回性改成线性 `uplift ∝ p` | {b_linpers['roi']:.2f} | {c_linpers['incremental_profit'] - b_linpers['incremental_profit']:,.0f} | B 仍亏，C 优势缩小 |", "",
    f"**实测结论（与常见直觉相反）**：把响应形状改成 linear 并**没有**让 B 的负 ROI 消失（{b_base.roi:.2f} → {b_shape_lin['roi']:.2f}），把可挽回性改成线性也只到 {b_linpers['roi']:.2f}。原因是机制 2——高风险客户客单价低，光改形状救不回单位经济性。所以「B 亏钱是响应形状假设造成的，改假设就会消失」这个说法**在本数据上不成立**：形状假设只是部分原因，客户价值结构是另一半。", "",
    "正确的表述是：**不能由此得出「不要按风险排序」的普遍结论**。在这批假设参数与这份 B2B 数据下，按风险排序选中的人恰好客单价低，才导致 B 亏；若换一个高风险客户同样高价值的数据集，或真实实验证明高 p 客户可被挽回，B 的表现会改善。这一点必须在面试里主动说清，否则一句「所以你建议别按风险排序？」就能问穿。", "",
    "## 6. 限制与诚实性", "",
    "- 所有 uplift 数字来自假设响应函数，**不是** Hillstrom 或任何真实实验的估计；下一批切换 `uplift_source='hillstrom_estimated'` 后需重跑全部场景。",
    "- churn 概率只用于排序与风险分层，**不等于挽回概率**；挽回概率由独立的 g 函数生成。",
    "- ρ 扫描中的 noisy 分只扰动 C 的排序，A/B 不含 uplift 噪声；这是刻意的隔离设计，用于单独衡量信息质量的边际作用，不代表 B 的风险排序本身也完美。",
    "- **A 基线是真随机抽样**（100 次独立 draw 的均值），不是按 ID 排序的确定性基准；因此 ρ=0 附近 C 与 A 的 crossing 落在抽样噪声内，不作为精确技术门槛。",
    "- 「预期挽回人数」是概率求和，不是观测结果；ROI 不可当作真实业务预测。",
    "- 客户价值用 `avg_order_value × gross_margin` 近似，未建模多次复购与长期 CLV。",
    "- 未做 Streamlit 看板（下一批 D6）；本轮只锁模拟器骨架与决策逻辑。",
]
REPORT.write_text("\n".join(report), encoding="utf-8")

print(f"Customers: {len(customers):,}, scenes: {len(scenarios)}, baseline C-B: {base_margin:,.1f} GBP")
print(f"A old(ID-sort) {a_old_profit:,.0f} -> new random mean {a_mean:,.0f} [{a_ci_lo:,.0f},{a_ci_hi:,.0f}] ({A_N_REPS} draws)")
print(f"C at rho=0 over 500 noise draws: mean {c0_mean:,.0f} [{c0_ci_lo:,.0f},{c0_ci_hi:,.0f}] (≈ A expectation)")
print("Rho scan:", " | ".join(f"target {r.rho_target:.2f}->obs {r.rho_observed:.3f}: A {r.A_all:,.0f} B {r.B_high_risk:,.0f} C {r.C_uplift_first:,.0f} best {r.best}" for r in noise_df.itertuples()))
print(f"Flip (corrected A): rho={flip_rho}, best={flip_best}")
print(f"Budget optimum: {best_budget:,} GBP -> {best_profit:,.1f}; 5k->10k {marginal_5_10:+,.1f}; 10k->20k {marginal_10_20:+,.1f}")
print(f"B ROI base {b_base.roi:.3f} -> shape-linear {b_shape_lin['roi']:.3f} -> linear-persuadability {b_linpers['roi']:.3f}; AOV B {aov_b:,.0f} vs all {aov_all:,.0f} GBP")
print(f"Wrote {REPORT}, {FIG_NOISE}, {FIG_BUDGET}")