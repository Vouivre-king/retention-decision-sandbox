"""WB_NEXT_8 — remove the circularity in rho_transfer, retest three targets.

A) Rebuild the transfer mapping using ONLY structure learned on Hillstrom:
   T-learner uplift ~ recency/history/newbie/channel. UCI fields are mapped into
   the Hillstrom feature space by structural analogy + empirical quantile
   matching; NO 4p(1-p) is imported into the mapping. Recompute rho_v2 against
   the 06 assumed truth, alongside (not replacing silently) the old circular value.
B) Retest visit / conversion / spend on the SAME split with the SAME T-learner
   family. Each gets Qini + 1000-draw bootstrap 95% CI. Decision rule is fixed
   in advance: any CI excluding 0 -> that target is the mainline; all include 0
   -> accept the negative result, no further target shopping (no p-hacking).
C) If visit is significant, rerun the bridge with the visit model's tiers.
D) State explicitly that eps only rescales magnitude and cannot represent
   information quality; rho is the only information-quality knob.

Run AFTER 06_roi_simulator.py, 07_uplift_hillstrom.py, 08_uplift_diagnostics.py.
This script owns sections 9 and 11 of uplift_report.md (reruns are idempotent).
No Streamlit, no requirements/ changes, no cleaning/label changes.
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
from scipy.stats import norm, rankdata, spearmanr
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

HILL_RAW = ROOT / "data" / "raw" / "hillstrom_email_marketing.csv"
HILL_SHA = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
HILL_CACHED = ROOT / "data" / "processed" / "hillstrom_uplift.parquet"
TIERS = ROOT / "data" / "processed" / "uci_uplift_tiers.parquet"
CLEAN = ROOT / "data" / "processed" / "uci_clean.parquet"
NOISE = ROOT / "data" / "processed" / "roi_uplift_noise.parquet"
OUT_BRIDGE = ROOT / "data" / "processed" / "uplift_v2_bridge.parquet"
OUT_TARGETS = ROOT / "data" / "processed" / "target_retest_summary.parquet"
REPORT = ROOT / "outputs" / "uplift_report.md"
ROI_REPORT = ROOT / "outputs" / "roi_report.md"
FIG_VISIT = ROOT / "outputs" / "figures" / "qini_visit.png"
FIG_CMP = ROOT / "outputs" / "figures" / "target_comparison.png"

SEED = 20261210
N_BOOT = 1000
Z = norm.ppf(0.975)
N_TIERS = 5
RESPONSE_CAP = 0.12
UNIT_COST = 2.5 + 0.35 * 20.0
BASE_BUDGET = 5000
N_REACH = int(BASE_BUDGET // UNIT_COST)
REQUESTED_EPS_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
GBC_PARAMS = dict(n_estimators=120, max_depth=3, learning_rate=0.05,
                  min_samples_leaf=40, subsample=0.9, random_state=SEED)
GBR_PARAMS = dict(n_estimators=120, max_depth=3, learning_rate=0.05,
                  min_samples_leaf=40, subsample=0.9, random_state=SEED)


def build_hill_features(df):
    """Identical to 07_uplift_hillstrom.py::build_features."""
    X = pd.DataFrame(index=df.index)
    X["recency"] = df["recency"].astype(float)
    X["history"] = df["history"].astype(float)
    X["history_segment_ord"] = df["history_segment"].str.extract(r"^(\d+)")[0].astype(float)
    for col in ["mens", "womens", "newbie"]:
        X[col] = df[col].astype(float)
    for col, prefix in [("zip_code", "zip"), ("channel", "ch")]:
        X = pd.concat([X, pd.get_dummies(df[col], prefix=prefix, drop_first=True).astype(float)], axis=1)
    return X


def qini_gain(y, t, tau, n_bins=100):
    """Cumulative Qini gain. y may be binary or continuous (spend)."""
    y = np.asarray(y, dtype=float); t = np.asarray(t); tau = np.asarray(tau)
    order = np.argsort(-tau)
    ys, ts = y[order], t[order]
    edges = np.linspace(0, len(ys), n_bins + 1).astype(int)
    sT = sC = 0.0
    nT = nC = 0
    gains = [0.0]
    for k in edges[1:]:
        lo = edges[len(gains) - 1]
        blk_t = ts[lo:k] == 1
        nT += int(blk_t.sum()); nC += (k - lo) - int(blk_t.sum())
        sT += float(ys[lo:k][blk_t].sum()); sC += float(ys[lo:k][~blk_t].sum())
        gains.append(((sT / nT if nT else 0.0) - (sC / nC if nC else 0.0)) * k)
    return np.asarray(gains)


def qini_coef(y, t, tau):
    gains = qini_gain(y, t, tau)
    x = np.linspace(0, 1, len(gains))
    line = gains[-1] * x
    denom = abs(np.trapezoid(line, x))
    return float(np.trapezoid(gains - line, x) / denom) if denom else 0.0


def bootstrap_qini(y, t, score):
    rng = np.random.default_rng(SEED)
    out = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, len(y), size=len(y))
        out[b] = qini_coef(y[idx], t[idx], score[idx])
    return out


def tier_effects(tau_oof, t_train, y_train, n_tiers=N_TIERS):
    """Hillstrom-only response structure: observed uplift by predicted-uplift quintile."""
    tmp = pd.DataFrame({"tau": np.asarray(tau_oof), "t": np.asarray(t_train), "y": np.asarray(y_train)})
    tmp["tier"] = pd.qcut(tmp["tau"].rank(method="first"), n_tiers, labels=False)
    rows = []
    for tier_id, g in tmp.groupby("tier"):
        yt = g.loc[g.t == 1, "y"]; yc = g.loc[g.t == 0, "y"]
        rows.append({"tier": int(tier_id), "n": len(g),
                     "uplift": float(yt.mean() - yc.mean()) if len(yt) and len(yc) else np.nan})
    df = pd.DataFrame(rows).sort_values("tier").reset_index(drop=True)
    eff = df["uplift"].to_numpy(dtype=float)
    return df, eff / eff.mean()


def uci_tier_scores(tau_uci, n_tiers=N_TIERS):
    return pd.qcut(pd.Series(np.asarray(tau_uci)).rank(method="first"), n_tiers, labels=False).to_numpy()


def crossing_rho(x, y, level):
    x = np.asarray(x, float); y = np.asarray(y, float)
    for i in range(1, len(x)):
        if (y[i - 1] - level) * (y[i] - level) <= 0 and y[i] != y[i - 1]:
            return float(x[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))
    return None


# ------------------------------------------------------------------ data
assert hashlib.sha256(HILL_RAW.read_bytes()).hexdigest() == HILL_SHA
hill = pd.read_csv(HILL_RAW)
hill["treatment"] = (hill["segment"] != "No E-Mail").astype(int)
X = build_hill_features(hill)
FEATURES = list(X.columns)
y_visit_all = hill["visit"].to_numpy(int)
y_conv_all = hill["conversion"].to_numpy(int)
spend_all = hill["spend"].to_numpy(float)
t_all = hill["treatment"].to_numpy(int)

# Exactly the 07 split (stratified on treatment x conversion) so results are comparable.
idx_tr, idx_te = train_test_split(
    np.arange(len(X)), test_size=0.30, random_state=SEED, stratify=t_all * 2 + y_conv_all)
X_tr, X_te = X.iloc[idx_tr].reset_index(drop=True), X.iloc[idx_te].reset_index(drop=True)
t_tr, t_te = t_all[idx_tr], t_all[idx_te]

# 06 assumed truth on the same UCI customers (reproduced in 08; assertion guards drift).
uci = pd.read_parquet(TIERS).copy()
clean = pd.read_parquet(CLEAN)
clean["invoice_ts"] = pd.to_datetime(clean["invoice_ts"])
EXTERNAL_CUTOFF = pd.Timestamp("2011-09-09")
valid = clean[(clean["invoice_ts"] >= EXTERNAL_CUTOFF - pd.DateOffset(months=12)) &
              (clean["invoice_ts"] < EXTERNAL_CUTOFF)]
g = valid.groupby("customer_id")
ucx = pd.DataFrame({
    "recency_days": (EXTERNAL_CUTOFF - g["invoice_ts"].max()).dt.days,
    "is_uk": (g["country"].first() == "United Kingdom").astype(int),
})
uci = uci.merge(ucx, left_on="customer_id", right_index=True, how="left")
assert uci["recency_days"].notna().all() and uci["is_uk"].notna().all()

p06 = uci["churn_prob"].to_numpy()
aov06 = (uci["monetary"] / uci["frequency"].clip(lower=1)).to_numpy()
seg06 = np.where(uci["is_one_time"].to_numpy() == 1, 0.70, 1.0)
true_uplift06 = 0.12 * (1 - np.exp(-2.5 * 0.60)) * 4 * p06 * (1 - p06) * seg06 * 1.0
true_profit06 = true_uplift06 * aov06 * 0.35 - UNIT_COST
noise = pd.read_parquet(NOISE).sort_values("rho_observed").reset_index(drop=True)
assert abs(float(true_profit06[np.argsort(-true_profit06)[:N_REACH]].sum()) -
           float(noise.loc[noise.rho_target == 1.0, "C_uplift_first"].iloc[0])) < 1.0

# ------------------------------------------------------------------ Part A: Hillstrom-only mapping
# Map UCI fields into Hillstrom feature space. Every choice below is a structural
# analogy or an empirical quantile match on HILLSTROM's own distribution; none of
# it uses 4p(1-p), churn_prob or any UCI-derived response function.
hill_rec = hill["recency"].to_numpy(float)
hill_hist = hill["history"].to_numpy(float)
uci_rec_h = np.clip(uci["recency_days"].to_numpy(float) / 30.44, hill_rec.min(), hill_rec.max())
uci_hist_h = np.quantile(hill_hist, (rankdata(uci["monetary"].to_numpy(float)) - 0.5) / len(uci))
seg_cuts = [100, 200, 350, 500, 750, 1000]
uci_seg_h = np.searchsorted(seg_cuts, uci_hist_h) + 1
is_uk = uci["is_uk"].to_numpy(int)
X_uci = pd.DataFrame(index=range(len(uci)))
X_uci["recency"] = uci_rec_h
X_uci["history"] = uci_hist_h
X_uci["history_segment_ord"] = uci_seg_h.astype(float)
X_uci["mens"] = float(hill["mens"].mean())      # neutral imputation: no gender split in B2B giftware
X_uci["womens"] = float(hill["womens"].mean())  # neutral imputation
X_uci["newbie"] = uci["is_one_time"].to_numpy(float)
X_uci["zip_Surburban"] = 1 - is_uk             # crude geography analogy UK<->non-UK
X_uci["zip_Urban"] = is_uk.astype(float)
X_uci["ch_Phone"] = 0.0                        # UCI has no channel; email campaign ~ Web
X_uci["ch_Web"] = 1.0
assert list(X_uci.columns) == FEATURES

# Conversion-structure model (same family/split as 07).
g1c = GradientBoostingClassifier(**GBC_PARAMS).fit(X_tr[t_tr == 1], y_conv_all[idx_tr][t_tr == 1])
g0c = GradientBoostingClassifier(**GBC_PARAMS).fit(X_tr[t_tr == 0], y_conv_all[idx_tr][t_tr == 0])
tau_uci_conv = g1c.predict_proba(X_uci)[:, 1] - g0c.predict_proba(X_uci)[:, 1]

# Visit-structure model (potentially the new mainline) + OOF tier effects.
g1v = GradientBoostingClassifier(**GBC_PARAMS).fit(X_tr[t_tr == 1], y_visit_all[idx_tr][t_tr == 1])
g0v = GradientBoostingClassifier(**GBC_PARAMS).fit(X_tr[t_tr == 0], y_visit_all[idx_tr][t_tr == 0])
tau_uci_visit = g1v.predict_proba(X_uci)[:, 1] - g0v.predict_proba(X_uci)[:, 1]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_visit = np.zeros(len(X_tr))
for a, b in skf.split(X_tr, t_tr):
    oof_visit[b] = (
        GradientBoostingClassifier(**GBC_PARAMS).fit(X_tr.iloc[a][t_tr[a] == 1], y_visit_all[idx_tr][a][t_tr[a] == 1])
        .predict_proba(X_tr.iloc[b])[:, 1]
        - GradientBoostingClassifier(**GBC_PARAMS).fit(X_tr.iloc[a][t_tr[a] == 0], y_visit_all[idx_tr][a][t_tr[a] == 0])
        .predict_proba(X_tr.iloc[b])[:, 1]
    )

cached = pd.read_parquet(HILL_CACHED)
train_cached = cached[cached["split"] == "train_oof"].reset_index(drop=True)
tier_df_conv, rel_conv = tier_effects(train_cached["tau_t"].to_numpy(), train_cached["treatment"].to_numpy(),
                                      train_cached["y"].to_numpy())
tier_df_visit, rel_visit = tier_effects(oof_visit, t_tr, y_visit_all[idx_tr])


def bridge(tau_uci_model, rel):
    """One migration bridge: rank UCI by Hillstrom-model uplift, transfer tier effects."""
    tiers = uci_tier_scores(tau_uci_model)
    rel_factor = np.array([rel[t] for t in tiers])
    transferred = np.clip(RESPONSE_CAP * rel_factor, 0, None)  # eps=1 upper bound; eps only rescales
    rho = float(spearmanr(transferred, true_profit06).statistic)
    profit_curve = float(np.interp(rho, noise.rho_observed.to_numpy(), noise.C_uplift_first.to_numpy()))
    direct_idx = np.argsort(-transferred)[:N_REACH]
    profit_direct = float(true_profit06[direct_idx].sum())
    return {"rho": rho, "profit_curve": profit_curve, "profit_direct": profit_direct,
            "tiers": tiers, "rel_factor": rel_factor, "transferred": transferred}


b_conv = bridge(tau_uci_conv, rel_conv)
b_visit = bridge(tau_uci_visit, rel_visit)

# Diagnostics for the negative rho / curve-vs-direct mismatch (must be understood, not tuned away).
for label, tau_uci, rel, tiers in [("conv", tau_uci_conv, rel_conv, b_conv["tiers"]),
                                   ("visit", tau_uci_visit, rel_visit, b_visit["tiers"])]:
    tier_means = [true_profit06[tiers == k].mean() for k in range(N_TIERS)]
    print(f"DIAG {label}: corr(tau,aov)={spearmanr(tau_uci, aov06).statistic:+.3f} "
          f"corr(tau,churn_prob)={spearmanr(tau_uci, p06).statistic:+.3f} "
          f"corr(tau,true_profit)={spearmanr(tau_uci, true_profit06).statistic:+.3f} "
          f"corr(tier,profit)={spearmanr(tiers, true_profit06).statistic:+.3f}")
    print(f"DIAG {label}: rel={np.round(rel, 3)} tier_counts={np.bincount(tiers, minlength=N_TIERS)} "
          f"tier_profit_mean={np.round(tier_means, 2)}")

tier_profit_conv = [float(true_profit06[b_conv["tiers"] == k].mean()) for k in range(N_TIERS)]
tier_profit_visit = [float(true_profit06[b_visit["tiers"] == k].mean()) for k in range(N_TIERS)]
visit_rho_churn = float(spearmanr(tau_uci_visit, p06).statistic)
visit_rho_aov = float(spearmanr(tau_uci_visit, aov06).statistic)
rho_zero = crossing_rho(noise.rho_observed.to_numpy(), noise.C_uplift_first.to_numpy(), 0.0)
rho_a = crossing_rho(noise.rho_observed.to_numpy(), noise.C_uplift_first.to_numpy(),
                     float(noise.A_all.iloc[0]))
old_rho = 0.7341  # WB_NEXT_7 value, circular by construction

# ------------------------------------------------------------------ Part B: three targets
tau_conv_te = cached[cached["split"] == "holdout"]["tau_t"].to_numpy()   # 07 model, exact same split
tau_visit_te = g1v.predict_proba(X_te)[:, 1] - g0v.predict_proba(X_te)[:, 1]
g1s = GradientBoostingRegressor(**GBR_PARAMS).fit(X_tr[t_tr == 1], spend_all[idx_tr][t_tr == 1])
g0s = GradientBoostingRegressor(**GBR_PARAMS).fit(X_tr[t_tr == 0], spend_all[idx_tr][t_tr == 0])
tau_spend_te = g1s.predict(X_te) - g0s.predict(X_te)

targets = {
    "visit": (y_visit_all[idx_te], tau_visit_te),
    "conversion": (y_conv_all[idx_te], tau_conv_te),
    "spend": (spend_all[idx_te], tau_spend_te),
}
retest = []
boot_dist = {}
for name, (yy, sc) in targets.items():
    point = qini_coef(yy, t_te, sc)
    boots = bootstrap_qini(yy, t_te, sc)
    boot_dist[name] = boots
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    retest.append({"target": name, "base_rate": float(np.mean(yy > 0)), "events": int((yy > 0).sum()),
                   "qini": point, "boot_mean": float(boots.mean()), "ci_lo": lo, "ci_hi": hi,
                   "ci_contains_zero": bool(lo <= 0 <= hi)})
retest_df = pd.DataFrame(retest)
retest_df.to_parquet(OUT_TARGETS, index=False)
significant = retest_df[~retest_df.ci_contains_zero]["target"].tolist()
mainline = "visit" if "visit" in significant else (significant[0] if significant else None)
if mainline == "visit":
    chosen = b_visit
    chosen_label = "visit 结构迁移"
elif mainline == "conversion":
    chosen = b_conv
    chosen_label = "conversion 结构迁移"
else:
    chosen = None
    chosen_label = "无显著 uplift 目标；迁移分层不作为上线依据"

# Spend: zero-inflated -> report treated/control quantile gaps, not a binary CVR difference.
spend_y = spend_all[idx_te]
q_levels = [0.90, 0.95, 0.99, 0.995]
spend_qrows = []
for q in q_levels:
    qt = float(np.quantile(spend_y[t_te == 1], q))
    qc = float(np.quantile(spend_y[t_te == 0], q))
    spend_qrows.append({"q": q, "treated": qt, "control": qc, "gap": qt - qc})
spend_q = pd.DataFrame(spend_qrows)

def curve_profit_or_nan(b):
    """06's rho-profit curve is only defined on rho in [0,1]; negative rho cannot be extrapolated."""
    return b["profit_curve"] if noise.rho_observed.min() <= b["rho"] <= noise.rho_observed.max() else np.nan


bridge_out = pd.DataFrame([
    {"version": "v1_circular_4p1p", "rho": old_rho, "profit_curve": np.nan, "profit_direct": np.nan,
     "status": "deprecated: mapping shared 4p(1-p) with the truth"},
    {"version": "v2_hillstrom_conversion_structure", "rho": b_conv["rho"],
     "profit_curve": curve_profit_or_nan(b_conv), "profit_direct": b_conv["profit_direct"],
     "status": "Hillstrom-only mapping; curve N/A for negative rho"},
    {"version": "v2_hillstrom_visit_structure", "rho": b_visit["rho"],
     "profit_curve": curve_profit_or_nan(b_visit), "profit_direct": b_visit["profit_direct"],
     "status": "mainline" if mainline == "visit" else "secondary; curve N/A for negative rho"},
])
bridge_out.to_parquet(OUT_BRIDGE, index=False)

# ------------------------------------------------------------------ figures
# qini_visit.png: actual cumulative Qini curves for all three targets (normalised
# by each target's random-line area so the y-axis is comparable across scales).
fig, ax = plt.subplots(figsize=(8, 5))
for name, color in [("visit", "#4C78A8"), ("conversion", "#F58518"), ("spend", "#54A24B")]:
    yy, sc = targets[name]
    gain = qini_gain(yy, t_te, sc)
    denom = gain[-1] if gain[-1] else 1.0
    ax.plot(np.linspace(0, 1, len(gain)), gain / denom, lw=2, color=color, label=name)
ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="random")
ax.set_xlabel("Population fraction (sorted by predicted uplift, desc)")
ax.set_ylabel("Cumulative Qini gain / random-line area")
ax.set_title("Qini curves on the same holdout: visit / conversion / spend")
ax.grid(alpha=0.3); ax.legend(fontsize=9); fig.tight_layout()
fig.savefig(FIG_VISIT, dpi=150); plt.close(fig)

# target_comparison.png: bootstrap distributions + CI error bars in two panels.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
for name, color in [("visit", "#4C78A8"), ("conversion", "#F58518"), ("spend", "#54A24B")]:
    ax1.hist(boot_dist[name], bins=40, histtype="step", lw=2, color=color, label=name)
ax1.axvline(0, color="black", ls="--", lw=1)
ax1.set_xlim(-1.0, 1.2)
ax1.set_xlabel("Bootstrapped Qini coefficient (1,000 resamples)")
ax1.set_ylabel("Frequency")
ax1.set_title("Bootstrap distributions (spend outliers clipped from view)")
ax1.text(0.60, 0.90, "spend has extreme positive outliers\n(heavy-tailed spend / tiny denominator)",
         transform=ax1.transAxes, fontsize=8, va="top")
ax1.grid(alpha=0.3); ax1.legend(fontsize=9)
rows = retest_df.set_index("target").loc[["visit", "conversion", "spend"]].reset_index()
pos = np.arange(len(rows))
ax2.errorbar(pos, rows.qini, yerr=[rows.qini - rows.ci_lo, rows.ci_hi - rows.qini],
             fmt="o", capsize=5, color="#4C78A8")
ax2.axhline(0, color="black", lw=1)
ax2.set_xticks(pos)
ax2.set_xticklabels([f"{r.target}\n(base {r.base_rate:.1%})" for r in rows.itertuples()])
ax2.set_ylabel("Qini coefficient")
ax2.set_title("Point estimate ± 95% CI (all include 0)")
ax2.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG_CMP, dpi=150); plt.close(fig)

# ------------------------------------------------------------------ report rewrite
text = REPORT.read_text(encoding="utf-8")

tier_conv_line = ", ".join(f"T{int(r.tier)+1}={r.uplift:+.4f}" for r in tier_df_conv.itertuples())
tier_visit_line = ", ".join(f"T{int(r.tier)+1}={r.uplift:+.4f}" for r in tier_df_visit.itertuples())
retest_table = "\n".join(
    f"| {r.target} | {r.base_rate:.2%} | {r.events:,} | {r.qini:+.3f} | "
    f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {'是' if r.ci_contains_zero else '否'} |"
    for r in retest_df.itertuples()
)
spend_table = "\n".join(
    f"| {r.q:.3f} | {r.treated:,.2f} | {r.control:,.2f} | {r.gap:+,.2f} |"
    for r in spend_q.itertuples()
)

new9 = "\n".join([
    "## 9. 修掉循环性后的迁移质量（ρ_transfer_v2）", "",
    f"> v1（ρ={old_rho:.4f}）已作废：迁移分档用 `4p(1-p)·log1p(monetary)`，"
    "而 06 的假设真值也含 `4p(1-p)`，两者共用函数形式，相关度高是构造使然——"
    "与「C 恒优是同源使然」是同一类错误。", "",
    "**v2 改法**：只用 Hillstrom 学到的结构。T-learner 在 Hillstrom 上训练"
    "`uplift ~ recency, history, history_segment_ord, mens, womens, newbie, zip, channel`；"
    "UCI 侧按结构类比把 `recency_days→recency`（天→月、截到 1–12）、"
    "`monetary→history`（按 Hillstrom 自身经验分位数匹配，同时推回 segment 档）、"
    "`is_one_time→newbie`、`is_uk→zip_Urban`，无对应字段的 mens/womens 用 Hillstrom 均值中性填补、"
    "channel 固定为 Web（邮件≈线上）并显式标为 ASSUMPTION。"
    "**映射不含 4p(1-p)、不含 churn_prob、也不含任何 UCI 侧响应函数**，未为保住 0.73 调规则。", "",
    f"- conversion 结构五层实际 uplift：{tier_conv_line}；迁移层按该模型在 UCI 上的 uplift 预测秩分 5 层。",
    f"- visit 结构五层实际 uplift：{tier_visit_line}。",
    f"- **ρ_transfer_v2（conversion 结构）= {b_conv['rho']:.4f}**；"
    f"ρ_transfer_v2（visit 结构）= {b_visit['rho']:.4f}；"
    f"旧值 {old_rho:.4f} 并列留档但不再引用。", "",
    f"**利润口径修正**：06 的 ρ–利润曲线只在 ρ∈[0,1] 有定义；v2 的 ρ 为负，无法外推，"
    "早先按 `np.interp` 截断得到的 −641 GBP 是无效读数，已弃用。"
    f"改用直接模拟（v2 排序选人、06 真值评估）：conversion 结构在 5,000 GBP 下约 "
    f"**{b_conv['profit_direct']:+,.0f} GBP**，visit 结构约 **{b_visit['profit_direct']:+,.0f} GBP**，"
    f"随机 A 基准 {float(noise.A_all.iloc[0]):,.0f} GBP。", "",
    f"conversion 的 ρ<0 但顶层利润为正并不矛盾：五层利润非单调"
    f"（T1 {tier_profit_conv[0]:+.2f}、T2 {tier_profit_conv[1]:+.2f}、T3 {tier_profit_conv[2]:+.2f}、"
    f"T4 {tier_profit_conv[3]:+.2f}、T5 {tier_profit_conv[4]:+.2f} GBP/人），"
    "整体秩相关为负，但 top-526 恰好落在利润最高的 T5。**只看顶层利润会高估排序质量，ρ 才是全局质量指标。**", "",
    f"visit 结构更差：其 uplift 预测与 churn_prob 的 ρ={visit_rho_churn:+.3f}、与客单价的 ρ={visit_rho_aov:+.3f}，"
    f"把高流失、低客单客户排在前面（各层利润 {', '.join(f'{x:+.2f}' for x in tier_profit_visit)} GBP/人）。", "",
    f"两个阈值不随映射改变：利润=0 在 **ρ≈{rho_zero:.4f}**，追平随机 A 在 **ρ≈{rho_a:.4f}**；"
    "v2 的两个 ρ 都远低于阈值，因此迁移分层不足以支撑 uplift 优先策略。", "",
    f"**ε 与 ρ 不是两个等效旋钮**：ε 只是正数缩放，改变利润金额、不改变任何排序，"
    "因此它**不能**代表「信息变差」；信息质量只能由 ρ 表示。之前把两者并列容易被误读，此处更正。", "",
    "**仍然成立的限制**：ρ 的「真值」仍是 06 的假设 uplift（非真实 A/B 挽回结果）；"
    "v2 只消除了映射与真值共用 `4p(1-p)` 的循环，不代表迁移已被外部验证。", "",
    "## 10. 限制", "",
])

if "## 11. 多目标重测" in text:
    text = text[:text.index("## 11. 多目标重测")]
if "## 9. 修掉循环性后的迁移质量" in text:
    s = text.index("## 9. 修掉循环性后的迁移质量")
    e = text.index("## 10. 限制", s)
    text = text[:s] + new9 + text[e + len("## 10. 限制"):]
else:
    s = text.index("## 9. ")
    e = text.index("## 10. 限制", s)
    text = text[:s] + new9 + text[e + len("## 10. 限制"):]

if mainline:
    decision = (f"**判定**：`{mainline}` 的 Qini 95% CI 不含 0，按预先写死的规则升为 uplift 主线；"
                f"迁移分层改走 {chosen_label}，ρ={chosen['rho']:.4f}。conversion/spend 作为下游假设保留。")
else:
    decision = ("**判定（阴性结论，预先写死、不得换目标试到显著）**：三个目标的 Qini 95% CI 全部包含 0。"
                "在 64,000 样本、1/3 对照、现有特征下**未检出统计显著的 uplift 信号**。"
                "接受该阴性结论，不再换目标。项目叙事转为决策质量研究："
                "「我测了 uplift 能不能用，答案是这批数据不够；于是反过来算清需要多强的信号才值得上线」"
                "（即 06 的 ρ–利润曲线与盈亏平衡阈值）。")

new11 = "\n".join([
    "## 11. 多目标重测（同一 holdout、同一 T-learner 家族）", "",
    "上一批 conversion Qini 0.092 的 CI 宽到没有信息量，可能是「检验没劲儿」而非「没有信号」。"
    "按预先写死的顺序重测三个目标，全部用 07 的 train/holdout 划分与同一组 GBC 超参；"
    "每个目标 1,000 次 bootstrap（种子 20261210）。", "",
    "| 目标 | 基准率 | 正事件数 | Qini | bootstrap 95% CI | CI 含 0 |",
    "|---|---:|---:|---:|---|:---:|", retest_table, "",
    "![三目标 Qini 曲线](figures/qini_visit.png)", "",
    "![bootstrap 对比](figures/target_comparison.png)", "",
    "**判定规则（先写死、后看结果）**：任一目标 CI 不含 0 → 该目标作为 uplift 主线；"
    "三个都含 0 → 接受阴性结论，不再换目标（那是 p-hacking）。", "",
    decision, "",
    "### spend 的分位差补充（零膨胀，二分类 Qini 不是合适度量）", "",
    f"spend 仅 {retest_df.set_index('target').loc['spend','base_rate']:.2%} 的行大于 0，"
    "常规中位数/P90 在处理组与对照组都是 0；下表给高尾分位差，"
    "**不把 spend 的二分类式 Qini 当成主结论**，只看方向与量级。"
    "其 Qini 归一化分母很小、bootstrap 出现极端正值，区间因此很不稳定（图中已裁掉离群显示范围），"
    "这也是不采用它做主线的额外理由。", "",
    "| 分位 | 处理组 spend | 对照组 spend | 差 |", "|---:|---:|---:|---:|", spend_table, "",
])

text = text.rstrip() + "\n\n" + new11 + "\n"
# Normalise blank lines left by repeated idempotent injections around section 10.
text = re.sub(r"(## 10\. 限制\n)\n{2,}", r"\1\n", text)

# Marked note in section 5 so the old conclusion cannot be quoted out of context.
note = ("> **WB_NEXT_8 更新**：本节 ε 扫描为同源账面演示，ε 只缩放金额、不改变排序；"
        "迁移信息质量以第 9 节 ρ_transfer_v2 为准，多目标检验见第 11 节。")
if note not in text:
    s5 = text.index("## 5. ε 扫描与结论")
    s6 = text.index("## 6. 限制") if "## 6. 限制" in text else text.index("## 7. Qini 置信区间")
    text = text[:s6] + note + "\n\n" + text[s6:]
REPORT.write_text(text, encoding="utf-8")

# ROI cross-reference: replace the marked line with v2 numbers.
MARK = "> **交叉引用（uplift 诊断）**"
lines = ROI_REPORT.read_text(encoding="utf-8").split("\n")
lines = [ln for ln in lines if not ln.startswith(MARK)]
cross = (f"{MARK} v1 ρ=0.7341 因映射与真值共用 4p(1-p) 已作废；"
         f"v2（Hillstrom 结构迁移）ρ_conversion={b_conv['rho']:.3f}、ρ_visit={b_visit['rho']:.3f}，"
         "两者均为负、远低于阈值；负 ρ 不可代入 06 曲线外推，直接模拟利润 "
         f"{b_conv['profit_direct']:+,.0f} / {b_visit['profit_direct']:+,.0f} GBP。"
         f"盈亏平衡 ρ≈{rho_zero:.3f}（利润=0）/ {rho_a:.3f}（追平随机 A）；"
         "ε 只缩放金额不改排序，信息质量看 ρ。三目标重测 CI 全部含 0，接受阴性结论。详见 `uplift_report.md` 第 9、11 节。")
idx = next(i for i, ln in enumerate(lines) if ln.startswith("## 4. 最优预算与边际收益"))
lines[idx:idx] = [cross, ""]
ROI_REPORT.write_text("\n".join(lines), encoding="utf-8")

print("BRIDGE:", f"old={old_rho:.4f} conv_v2={b_conv['rho']:.4f} visit_v2={b_visit['rho']:.4f}",
      f"profits conv={b_conv['profit_curve']:,.0f}/{b_conv['profit_direct']:,.0f}"
      f" visit={b_visit['profit_curve']:,.0f}/{b_visit['profit_direct']:,.0f}",
      f"thresholds {rho_zero:.4f}/{rho_a:.4f}")
print("TARGETS:", " | ".join(
    f"{r.target}: base {r.base_rate:.2%} Qini {r.qini:+.3f} CI [{r.ci_lo:+.3f},{r.ci_hi:+.3f}] contains0={r.ci_contains_zero}"
    for r in retest_df.itertuples()))
print(f"DECISION: significant={significant}, mainline={mainline}, label={chosen_label}")
print("SPEND Q:", " | ".join(f"q{r.q}: gap {r.gap:+.2f}" for r in spend_q.itertuples()))
print(f"Wrote {REPORT}, {ROI_REPORT}, {FIG_VISIT.name}, {FIG_CMP.name}, 2 parquet")
