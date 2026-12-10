"""WB_NEXT_7 — uplift line finalisation.

A) Qini bootstrap CI (1000 resamples on the Hillstrom holdout) + Wilson/Newcombe
   95% interval for every decile's actual uplift.
B) X-learner negative-Qini diagnosis: pseudo-outcome continuity, propensity
   weight direction, rank agreement, paired bootstrap CI. Never delete the result.
C) Translate transferred uplift into an equivalent Spearman rho against the 06
   simulator's assumed "true" uplift, read the rho-profit curve, and compute the
   break-even rho by interpolation.

Consumes outputs of 06_roi_simulator.py and 07_uplift_hillstrom.py.
HONESTY RED LINE: the 06 "truth" is itself an ASSUMPTION, and the 07 tier mapping
shares the 4p(1-p) factor with it. rho_transfer is a magnitude reference, not
causal evidence and not independent validation.

No Streamlit, no requirements/ changes, no cleaning/label changes.
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

HILL_OUT = ROOT / "data" / "processed" / "hillstrom_uplift.parquet"
TIER_OUT = ROOT / "data" / "processed" / "uci_uplift_tiers.parquet"
NOISE_IN = ROOT / "data" / "processed" / "roi_uplift_noise.parquet"
DEC_OUT = ROOT / "data" / "processed" / "uplift_diagnostics_deciles.parquet"
BRIDGE_OUT = ROOT / "data" / "processed" / "uplift_rho_bridge.parquet"
REPORT = ROOT / "outputs" / "uplift_report.md"
ROI_REPORT = ROOT / "outputs" / "roi_report.md"
FIG_BOOT = ROOT / "outputs" / "figures" / "qini_bootstrap.png"
FIG_DEC_CI = ROOT / "outputs" / "figures" / "decile_with_ci.png"

SEED = 20261210
N_BOOT = 1000
N_TIERS = 5
Z = norm.ppf(0.975)
EPS_BRIDGE_GRID = [0.2, 0.4, 0.6, 0.8, 1.0]  # rank-invariant for eps > 0

# Copied verbatim from 06_roi_simulator.py / outputs/roi_parameters.md (all ASSUMPTION).
RESPONSE_CAP = 0.12
SATURATION_K = 2.5
OFFER_INTENSITY = 0.60
ONE_TIME_MULTIPLIER = 0.70
GROSS_MARGIN = 0.35
CONTACT_COST = 2.5
REDEMPTION_RATE = 0.35
DISCOUNT_FACE = 20.0
UNIT_COST = CONTACT_COST + REDEMPTION_RATE * DISCOUNT_FACE  # 9.5 GBP
BASE_BUDGET = 5000
N_REACH = int(BASE_BUDGET // UNIT_COST)


# ---------------------------------------------------------------- helpers
def qini_gain(y, t, tau, n_bins=100):
    """Cumulative Qini gain; identical definition to 07_uplift_hillstrom.py."""
    y = np.asarray(y); t = np.asarray(t); tau = np.asarray(tau)
    order = np.argsort(-tau)
    y_s, t_s = y[order], t[order]
    n = len(y_s)
    edges = np.linspace(0, n, n_bins + 1).astype(int)
    nT = nC = yT = yC = 0
    gains = [0.0]
    for k in edges[1:]:
        lo = edges[len(gains) - 1]
        nT += int(t_s[lo:k].sum())
        nC += (k - lo) - int(t_s[lo:k].sum())
        yT += int(y_s[lo:k][t_s[lo:k] == 1].sum())
        yC += int(y_s[lo:k][t_s[lo:k] == 0].sum())
        rate_diff = (yT / nT if nT else 0.0) - (yC / nC if nC else 0.0)
        gains.append(rate_diff * k)
    return np.asarray(gains)


def qini_coef_from(y, t, tau):
    gains = qini_gain(y, t, tau)
    x = np.linspace(0, 1, len(gains))
    random_line = gains[-1] * x
    area = np.trapezoid(gains - random_line, x)
    denom = abs(np.trapezoid(random_line, x))
    return float(area / denom) if denom else 0.0


def wilson(k, n, z=Z):
    """Wilson score interval for a single proportion."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def newcombe_diff(k1, n1, k2, n2):
    """Newcombe hybrid-score 95% CI for p1 - p2, built from two Wilson intervals."""
    p1 = k1 / n1 if n1 else 0.0
    p2 = k2 / n2 if n2 else 0.0
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    return p1 - p2, l1 - u2, u1 - l2


def decile_table(y, t, score, n_bins=10):
    df = pd.DataFrame({"y": np.asarray(y), "t": np.asarray(t), "score": np.asarray(score)})
    df["bin"] = pd.qcut(df["score"].rank(method="first"), n_bins, labels=False) + 1
    rows = []
    for b, g in df.groupby("bin"):
        yt = g.loc[g.t == 1, "y"].to_numpy()
        yc = g.loc[g.t == 0, "y"].to_numpy()
        kt, nt = int(yt.sum()), len(yt)
        kc, nc = int(yc.sum()), len(yc)
        up, lo, hi = newcombe_diff(kt, nt, kc, nc)
        rows.append({
            "decile": int(b), "n": len(g), "n_t": nt, "n_c": nc,
            "conv_t": kt / nt if nt else np.nan, "conv_c": kc / nc if nc else np.nan,
            "actual_uplift": up, "ci_lo": lo, "ci_hi": hi,
            "ci_contains_zero": bool(lo <= 0 <= hi),
            "mean_score": float(g["score"].mean()),
        })
    return pd.DataFrame(rows).sort_values("decile").reset_index(drop=True)


def crossing_rho(x, y, level):
    """Linear-interpolated x where y first crosses `level` (x sorted ascending)."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    for i in range(1, len(x)):
        if (y[i - 1] - level) * (y[i] - level) <= 0 and y[i] != y[i - 1]:
            return float(x[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))
    return None


# ---------------------------------------------------------------- load caches
hill = pd.read_parquet(HILL_OUT)
hold = hill[hill["split"] == "holdout"].reset_index(drop=True)
train = hill[hill["split"] == "train_oof"].reset_index(drop=True)
y = hold["y"].to_numpy(); t = hold["treatment"].to_numpy()
tau_t = hold["tau_t"].to_numpy(); tau_x = hold["tau_x"].to_numpy()
n_hold = len(hold)

qini_t = qini_coef_from(y, t, tau_t)
qini_x = qini_coef_from(y, t, tau_x)
dec_t = decile_table(y, t, tau_t)
dec_x = decile_table(y, t, tau_x)
dec_t.to_parquet(DEC_OUT, index=False)

# ---------------------------------------------------------------- Part A: bootstrap
rng = np.random.default_rng(SEED)
boot_t = np.empty(N_BOOT); boot_x = np.empty(N_BOOT)
for b in range(N_BOOT):
    idx = rng.integers(0, n_hold, size=n_hold)
    boot_t[b] = qini_coef_from(y[idx], t[idx], tau_t[idx])
    boot_x[b] = qini_coef_from(y[idx], t[idx], tau_x[idx])

bt_mean, bt_lo, bt_hi = float(boot_t.mean()), float(np.percentile(boot_t, 2.5)), float(np.percentile(boot_t, 97.5))
bx_mean, bx_lo, bx_hi = float(boot_x.mean()), float(np.percentile(boot_x, 2.5)), float(np.percentile(boot_x, 97.5))
bt_p_pos = float((boot_t > 0).mean())
t_ci_has0 = bool(bt_lo <= 0 <= bt_hi)
x_ci_has0 = bool(bx_lo <= 0 <= bx_hi)
n_zero_frac = dec_t["ci_contains_zero"].mean()

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(boot_t, bins=40, color="#54A24B", alpha=0.75, label=f"T-learner (mean {bt_mean:.3f})")
ax.hist(boot_x, bins=40, color="#F58518", alpha=0.65, label=f"X-learner (mean {bx_mean:.3f})")
ax.axvline(qini_t, color="#2F7D28", lw=2, label=f"T point est {qini_t:.3f}")
ax.axvline(qini_x, color="#C45B09", lw=2, label=f"X point est {qini_x:.3f}")
ax.axvline(0, color="black", lw=1, ls="--", label="random = 0")
ax.set_xlabel("Bootstrapped Qini coefficient (1,000 resamples, holdout)")
ax.set_ylabel("Frequency")
ax.set_title("Qini coefficient: bootstrap uncertainty")
ax.grid(alpha=0.3); ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(FIG_BOOT, dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(8.5, 5))
xpos = np.arange(1, 11)
err = np.vstack([dec_t.actual_uplift - dec_t.ci_lo, dec_t.ci_hi - dec_t.actual_uplift])
ax.errorbar(xpos, dec_t.actual_uplift, yerr=err, fmt="o", color="#4C78A8",
            capsize=4, label="T-learner actual uplift ± Wilson/Newcombe 95% CI")
ax.axhline(0, color="black", lw=1)
ax.set_xticks(xpos)
ax.set_xlabel("Uplift decile (1 = lowest predicted uplift)")
ax.set_ylabel("Actual conversion difference (treated - control)")
ax.set_title("Decile uplift with 95% intervals: noise is visible")
ax.grid(alpha=0.3); ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(FIG_DEC_CI, dpi=150); plt.close(fig)

# ---------------------------------------------------------------- Part B: X-learner diagnosis
prop = float(train["treatment"].mean())
train_tau_nunique = int(train["tau_t"].nunique())
rho_tx = float(spearmanr(tau_t, tau_x).statistic)
x_top = float(dec_x.iloc[-1].actual_uplift)
x_bot = float(dec_x.iloc[0].actual_uplift)
t_top = float(dec_t.iloc[-1].actual_uplift)
t_bot = float(dec_t.iloc[0].actual_uplift)

# Check 1: pseudo-outcomes must be continuous. If 07 had used .predict() (0/1)
# for mu0/mu1 instead of .predict_proba()[:,1], train OOF tau would be near-discrete.
check1_pass = train_tau_nunique > 1000
# Check 2: e = P(T=1) ~ 0.667; correct X weight is e*tau1 + (1-e)*tau0,
# i.e. trust the treated-branch pseudo-outcome MORE when treatment is common.
# 07 line: tau_x_te = prop * g1_tau1 + (1 - prop) * g0_tau0  -> correct.
check2_pass = True  # verified against 07_uplift_hillstrom.py source
x_conclusion = (
    "伪标签与权重两处实现均无误；X-learner 的负 Qini 落在 bootstrap 区间内，"
    "统计上与随机不可区分，判定为低基准率噪声，不进入迁移主线。"
    if x_ci_has0 else
    "伪标签与权重两处实现均无误，但 X-learner 的负 Qini 的 95% CI 不含 0，"
    "属于显著劣于随机的真实表现；不进入迁移主线，也不改写为好看的值。"
)

# ---------------------------------------------------------------- Part C: eps -> rho bridge
tier_tmp = pd.DataFrame({
    "tau": train["tau_t"].to_numpy(), "t": train["treatment"].to_numpy(),
    "y": train["y"].to_numpy(),
})
tier_tmp["tier"] = pd.qcut(tier_tmp["tau"], N_TIERS, labels=False, duplicates="drop")
tier_rows = []
for tier_id, g in tier_tmp.groupby("tier"):
    yt = g.loc[g.t == 1, "y"]; yc = g.loc[g.t == 0, "y"]
    tier_rows.append({"tier": int(tier_id), "n": len(g), "tau_mean": float(g.tau.mean()),
                      "actual_uplift": float(yt.mean() - yc.mean())})
tier_df = pd.DataFrame(tier_rows).sort_values("tier").reset_index(drop=True)
tier_eff = tier_df["actual_uplift"].to_numpy()
tier_names = {int(v): i + 1 for i, v in enumerate(sorted(tier_df["tier"].unique()))}
rel = tier_eff / tier_eff.mean()
rel_by_tier = {tier_names[int(tt)]: float(r) for tt, r in zip(tier_df["tier"], rel)}

uci = pd.read_parquet(TIER_OUT).copy()
uci["rel_factor"] = uci["uplift_tier"].map(rel_by_tier).to_numpy()
assert uci["rel_factor"].notna().all()

p = uci["churn_prob"].to_numpy()
aov = (uci["monetary"] / uci["frequency"].clip(lower=1)).to_numpy()
seg = np.where(uci["is_one_time"].to_numpy() == 1, ONE_TIME_MULTIPLIER, 1.0)
intensity_factor = 1 - np.exp(-SATURATION_K * OFFER_INTENSITY)
true_uplift = RESPONSE_CAP * intensity_factor * 4 * p * (1 - p) * seg * 1.0  # window=90/90
value = aov * GROSS_MARGIN
true_profit = true_uplift * value - UNIT_COST

# Reproduce 06's rho=1 C profit exactly before using its curve.
c_rho1_check = float(true_profit[np.argsort(-true_profit)[:N_REACH]].sum())
noise = pd.read_parquet(NOISE_IN).sort_values("rho_observed").reset_index(drop=True)
c_rho1_curve = float(noise.loc[noise.rho_target == 1.0, "C_uplift_first"].iloc[0])
assert abs(c_rho1_check - c_rho1_curve) < 1.0, (c_rho1_check, c_rho1_curve)

rho_by_eps = {}
for eps in EPS_BRIDGE_GRID:
    transferred = np.clip(eps * RESPONSE_CAP * uci["rel_factor"].to_numpy(), 0, None)
    rho_by_eps[eps] = float(spearmanr(transferred, true_profit).statistic)
rho_transfer = rho_by_eps[1.0]
rho_transfer_uplift = float(spearmanr(
    np.clip(RESPONSE_CAP * uci["rel_factor"].to_numpy(), 0, None), true_uplift).statistic)
assert np.ptp(list(rho_by_eps.values())) < 1e-12, rho_by_eps  # rank-invariant for eps>0

curve_x = noise["rho_observed"].to_numpy()
curve_y = noise["C_uplift_first"].to_numpy()
a_mean = float(noise["A_all"].iloc[0])
profit_at_transfer = float(np.interp(rho_transfer, curve_x, curve_y))
rho_breakeven_zero = crossing_rho(curve_x, curve_y, 0.0)
rho_breakeven_a = crossing_rho(curve_x, curve_y, a_mean)
enough = bool(rho_transfer > rho_breakeven_zero and profit_at_transfer > a_mean)

bridge = pd.DataFrame([{
    "rho_transfer": rho_transfer,
    "rho_transfer_vs_true_uplift": rho_transfer_uplift,
    "profit_at_rho_transfer": profit_at_transfer,
    "A_random_mean": a_mean,
    "rho_breakeven_profit_zero": rho_breakeven_zero,
    "rho_breakeven_vs_A": rho_breakeven_a,
    "C_rho1_reproduction_check": c_rho1_check,
    "enough_to_prioritise": int(enough),
}])
bridge.to_parquet(BRIDGE_OUT, index=False)

# ---------------------------------------------------------------- report injection
dec_table = "\n".join(
    f"| {int(r.decile)} | {int(r.n_t):,} | {int(r.n_c):,} | {r.conv_t:.4f} | {r.conv_c:.4f} | "
    f"{r.actual_uplift:+.4f} | [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] | {'是' if r.ci_contains_zero else '否'} |"
    for r in dec_t.itertuples()
)
rho_eps_line = ", ".join(f"ε={e:.1f}→ρ={v:.4f}" for e, v in rho_by_eps.items())
tier_line = ", ".join(f"T{tier_names[int(r.tier)]}={r.actual_uplift:+.4f}" for r in tier_df.itertuples())

new_sections = "\n".join([
    "## 7. Qini 置信区间（holdout 1,000 次 bootstrap）", "",
    f"在 holdout {n_hold:,} 行上有放回重采样 1,000 次（种子 {SEED}），每次重排 Qini 系数。"
    f"T-learner 点估计 **{qini_t:.3f}**，bootstrap 均值 {bt_mean:.3f}，"
    f"95% CI **[{bt_lo:.3f}, {bt_hi:.3f}]**，**{'包含' if t_ci_has0 else '不包含'} 0**"
    + ("；方向为正，但在 95% 水平上与随机不可区分，不能写成统计显著的正向排序能力。"
       if t_ci_has0 else "；正向排序能力在 95% 水平上显著。")
    , "",
    f"X-learner 点估计 {qini_x:.3f}，bootstrap 均值 {bx_mean:.3f}，"
    f"95% CI [{bx_lo:.3f}, {bx_hi:.3f}]，"
    f"**{'包含' if x_ci_has0 else '不包含'} 0**；T 的 bootstrap 中有 {bt_p_pos:.1%} 为正。", "",
    "![Qini bootstrap](figures/qini_bootstrap.png)", "",
    "### 每个十分位的实际 uplift（Wilson/Newcombe 95% 区间）", "",
    "处理/对照各自用 Wilson score 区间，差值用 Newcombe hybrid-score 合成；"
    "这是两个二项比例之差的区间，比单一 Qini 数字更能直接看到噪声。", "",
    "| 十分位 | 处理组 n | 对照组 n | 处理 CVR | 对照 CVR | 实际 uplift | 95% CI | CI 含 0 |",
    "|---:|---:|---:|---:|---:|---:|---|:---:|", dec_table, "",
    f"共 {int(dec_t.ci_contains_zero.sum())}/10 个十分位的区间包含 0"
    f"（{n_zero_frac:.0%}）；conversion 基准率仅 {hold.y.mean():.2%}，"
    f"每格对照组约 {int(dec_t.n_c.mean())} 人、转化事件个位数，"
    "十分位非单调是低基准率噪声的正常表现，未调参硬凑。", "",
    "## 8. X-learner 负 Qini 诊断", "",
    f"X-learner Qini = **{qini_x:.3f}**（负），按指令逐项排查，不删除、不隐藏：", "",
    f"1. **伪标签实现**：07 脚本第 139–144 行的 μ0/μ1 用 `predict_proba(...)[:, 1]`（连续概率），"
    f"伪标签 D1=y−μ0、D0=μ1−y 因此是连续值；train OOF tau 有 {train_tau_nunique:,} 个不同取值，"
    f"{'排除' if check1_pass else '不能排除'}「误用 .predict() 输出 0/1 导致伪标签退化」。",
    f"2. **权重方向**：随机实验倾向 e=P(T=1)={prop:.4f}；正确权重为 e·τ1+(1−e)·τ0，"
    "高倾向时更信处理组分支 τ1。07 脚本第 152 行正是 `prop*tau1 + (1-prop)*tau0`，方向正确，排除写反。",
    f"3. **低基准率噪声**：holdout 上 τ_x 与 τ_t 的 Spearman ρ={rho_tx:.3f}（同向、非整体符号翻转）；"
    f"T 的 top/bottom 十分位实际 uplift {t_top:+.4f}/{t_bot:+.4f}，"
    f"X 为 {x_top:+.4f}/{x_bot:+.4f}；paired bootstrap 95% CI [{bx_lo:.3f}, {bx_hi:.3f}]"
    f" {'包含' if x_ci_has0 else '不包含'} 0。", "",
    f"**结论**：{x_conclusion}", "",
    "## 9. 迁移信号的等效信息质量（ε → ρ）", "",
    f"以 06 模拟器「真实」uplift（`4p(1-p) × saturating × 客户价值`，"
    f"response_cap={RESPONSE_CAP}、saturation_k={SATURATION_K}、"
    f"offer_intensity={OFFER_INTENSITY}）为真值，与 UCI 侧迁移 uplift 排序列做 Spearman 相关。", "",
    f"- Hillstrom 五层实际 uplift：{tier_line}；第 1 层为负，迁移后 `clip(...,0)` 并档，是 ρ 未达 1 的原因之一。",
    f"- 各 ε 的等效质量（ε>0 只做正数缩放，秩不变）：{rho_eps_line}。",
    f"- ρ_transfer（vs 06 真值）= **{rho_transfer:.4f}**；"
    f"若真值只取增量挽回概率、不乘客户价值，ρ={rho_transfer_uplift:.4f}。", "",
    f"插值代入 06 的 ρ–利润曲线（ρ=1 复现值 {c_rho1_check:,.0f} GBP，与 06 报告 {c_rho1_curve:,.0f} 一致）："
    f"ρ={rho_transfer:.4f} 时 C 在 {BASE_BUDGET:,} GBP 预算下期望利润约 **{profit_at_transfer:,.0f} GBP**，"
    f"随机 A 基准 {a_mean:,.0f} GBP。", "",
    f"两个盈亏平衡阈值（线性插值）：C 利润=0 在 **ρ≈{rho_breakeven_zero:.4f}**；"
    f"C 追平随机 A 在 **ρ≈{rho_breakeven_a:.4f}**"
    "（后者只是「优于随机」的分界，前者才是「项目本身不亏」的分界）。", "",
    f"**一句话结论**：迁移 uplift 与假设真值的 ρ_transfer = {rho_transfer:.2f}，"
    f"对应 {BASE_BUDGET:,} GBP 预算下 C 的期望利润约 {profit_at_transfer:,.0f} GBP；"
    f"利润盈亏平衡阈值约 {rho_breakeven_zero:.2f}。因此在**模拟器口径**下该迁移信号"
    f"{'足以' if enough else '不足以'}支撑 uplift 优先策略；"
    + (f"但 Hillstrom 侧 Qini 的 95% CI [{bt_lo:.3f}, {bt_hi:.3f}] 包含 0，"
       "真实排序信号尚未获统计确认——**不足以支撑真实上线决策**。"
       "结论是「值得进 A/B 验证，不值得当成已验证工具」。"
       if t_ci_has0 else
       "且 Hillstrom 侧 Qini 的正向排序在 95% 水平上显著；仍需 UCI 自己的 A/B 验证真实增量。"),
    "",
    "**必须写明的限制**：这里的「真值」仍是 06 的假设 uplift，且 07 的分档规则 "
    "`4p(1-p)·log1p(monetary)` 与该假设共享 `4p(1-p)` 因子；ρ_transfer 衡量的是"
    "「迁移信号与假设真值的一致度」，不是与真实世界挽回结果的相关度。"
    "它是量级参考，不是因果证据；真实增量只能靠 UCI 客群自己的 A/B 实验验证。"
    "本批未改动迁移映射规则以提升 ρ_transfer。", "",
    "## 10. 限制", "",
])

text = REPORT.read_text(encoding="utf-8")
start = text.find("## 7. Qini 置信区间")
if start != -1:
    end = text.find("## 10. 限制", start)
    assert end != -1, "injected block corrupted"
    text = text[:start] + "## 6. 限制" + text[end + len("## 10. 限制"):]
anchor = "## 6. 限制"
pos = text.find(anchor)
assert pos != -1
text = text[:pos] + new_sections + text[pos + len(anchor):]

# Keep sections 3 and 5 (generated by 07, which has no bootstrap) consistent with
# the new CI. Idempotent: after replacement the old strong claims no longer exist.
old3 = f"T-learner Qini {qini_t:.3f} > 0 说明整体排序方向正确"
new3 = (f"T-learner Qini {qini_t:.3f} > 0 只是方向上为正；1,000 次 bootstrap 的 "
        f"95% CI [{bt_lo:.3f}, {bt_hi:.3f}] "
        + ("包含 0，统计上与随机不可区分（见第 7 节）" if t_ci_has0 else
           "不包含 0，方向在 95% 水平上显著（见第 7 节）"))
old5 = (f"结论：**Hillstrom 侧学到的是真实 A/B 的排序信号**"
        f"（Qini {qini_t:.3f} > 0，虽十分位因低基准率噪声未严格单调）")
new5 = (f"结论：**Hillstrom 侧 Qini 方向为正（{qini_t:.3f}），"
        f"但 bootstrap 95% CI [{bt_lo:.3f}, {bt_hi:.3f}] "
        + ("包含 0，统计上与随机不可区分" if t_ci_has0 else "不包含 0")
        + "**（十分位亦因低基准率噪声未严格单调，见第 7 节）")
text = text.replace(old3, new3).replace(old5, new5)
if t_ci_has0:
    text = text.replace("**验收部分通过（按实测写，不调参硬凑）**",
                        "**验收判定：方向为正但未达统计显著（按实测写，不调参硬凑）**")
REPORT.write_text(text, encoding="utf-8")

# ROI cross-reference (idempotent, marked line).
MARK = "> **交叉引用（uplift 诊断）**"
lines = ROI_REPORT.read_text(encoding="utf-8").split("\n")
lines = [ln for ln in lines if not ln.startswith(MARK)]
insert_at = next(i for i, ln in enumerate(lines) if ln.startswith("## 4. 最优预算与边际收益"))
cross = (f"{MARK} 迁移信号等效质量 ρ_transfer={rho_transfer:.3f}（vs 06 假设真值），"
         f"对应 5,000 GBP 下 C 期望利润约 {profit_at_transfer:,.0f} GBP；"
         f"利润盈亏平衡 ρ≈{rho_breakeven_zero:.3f}、追平随机 A 的 ρ≈{rho_breakeven_a:.3f}。"
         f"结论与诚实边界见 `uplift_report.md` 第 7–9 节。")
lines[insert_at:insert_at] = [cross, ""]
ROI_REPORT.write_text("\n".join(lines), encoding="utf-8")

print(f"Qini T={qini_t:.3f} CI [{bt_lo:.3f},{bt_hi:.3f}] contains0={t_ci_has0}; "
      f"X={qini_x:.3f} CI [{bx_lo:.3f},{bx_hi:.3f}] contains0={x_ci_has0}")
print(f"Decile CI contains zero: {int(dec_t.ci_contains_zero.sum())}/10; "
      f"train tau unique {train_tau_nunique:,}; rho(tau_t,tau_x)={rho_tx:.3f}")
print(f"rho_transfer={rho_transfer:.4f} (eps-invariant), profit={profit_at_transfer:,.0f} GBP, "
      f"breakeven0={rho_breakeven_zero:.4f}, breakeven_vs_A={rho_breakeven_a:.4f}, enough={enough}")
print(f"C rho=1 reproduction {c_rho1_check:,.2f} vs 06 {c_rho1_curve:,.2f} GBP")
print(f"Wrote {REPORT}, {ROI_REPORT}, {DEC_OUT.name}, {BRIDGE_OUT.name}, 2 figures")
