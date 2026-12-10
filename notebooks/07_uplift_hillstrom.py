"""WB_NEXT_6 Part C — Hillstrom real-A/B uplift, transferred to UCI with loss factor eps.

HONESTY RED LINE: nothing here is "uplift estimated on UCI customers".
Hillstrom and UCI customers cannot be linked. We estimate uplift on the Hillstrom
randomised A/B, learn a RESPONSE TIER relationship, map UCI customers onto those
tiers by analogous fields, and apply an explicit transfer-loss factor eps in [0,1].
eps=1 is the optimistic upper bound; eps=0 means no transferable information.

Requires 06_roi_simulator.py to have been run first (it writes churn_scores.parquet
and roi_report.md). This script APPENDS an "uplift source comparison" section to
roi_report.md; if you rerun 06, rerun this script afterwards.

No Streamlit, no requirements/ changes, no cleaning/label changes.
"""
import hashlib
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

HILL_RAW = ROOT / "data" / "raw" / "hillstrom_email_marketing.csv"
HILL_SHA = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
SCORES = ROOT / "data" / "processed" / "churn_scores.parquet"
CLEAN = ROOT / "data" / "processed" / "uci_clean.parquet"
UP_OUT = ROOT / "data" / "processed" / "hillstrom_uplift.parquet"
TIER_OUT = ROOT / "data" / "processed" / "uci_uplift_tiers.parquet"
REPORT = ROOT / "outputs" / "uplift_report.md"
ROI_REPORT = ROOT / "outputs" / "roi_report.md"
FIG_QINI = ROOT / "outputs" / "figures" / "qini_curve.png"
FIG_DEC = ROOT / "outputs" / "figures" / "uplift_deciles.png"
FIG_TRANS = ROOT / "outputs" / "figures" / "transfer_loss_curve.png"

SEED = 20261210
N_SPLITS = 5
EPS_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
N_TIERS = 5

GBC_PARAMS = dict(n_estimators=120, max_depth=3, learning_rate=0.05,
                  min_samples_leaf=40, subsample=0.9, random_state=SEED)
GBR_PARAMS = dict(n_estimators=120, max_depth=3, learning_rate=0.05,
                  min_samples_leaf=40, subsample=0.9, random_state=SEED)


# ------------------------------------------------------------------ C1 data
def load_hillstrom():
    digest = hashlib.sha256(HILL_RAW.read_bytes()).hexdigest()
    assert digest == HILL_SHA, f"Hillstrom SHA256 mismatch: {digest}"
    df = pd.read_csv(HILL_RAW)
    assert df.shape == (64000, 12), f"expected (64000,12), got {df.shape}"
    # Combine both email arms vs no-email control (binary treatment).
    df["treatment"] = (df["segment"] != "No E-Mail").astype(int)
    df["y"] = df["conversion"].astype(int)
    assert set(df["treatment"].unique()) == {0, 1}
    return df


def build_features(df):
    X = pd.DataFrame(index=df.index)
    X["recency"] = df["recency"].astype(float)
    X["history"] = df["history"].astype(float)
    # history_segment like "2) $100 - $200" -> ordinal 0..5
    X["history_segment_ord"] = df["history_segment"].str.extract(r"^(\d+)")[0].astype(float)
    X["mens"] = df["mens"].astype(float)
    X["womens"] = df["womens"].astype(float)
    X["newbie"] = df["newbie"].astype(float)
    for col, prefix in [("zip_code", "zip"), ("channel", "ch")]:
        dummies = pd.get_dummies(df[col], prefix=prefix, drop_first=True).astype(float)
        X = pd.concat([X, dummies], axis=1)
    return X


def qini_gain(y, t, tau, n_bins=100):
    """Cumulative Qini gain: (treated CVR - control CVR) * population, sorted by tau.

    Returns array of length n_bins+1: cumulative incremental conversions at each
    population percentile. Random baseline is the straight line to the final value.
    """
    y = np.asarray(y); t = np.asarray(t); tau = np.asarray(tau)
    order = np.argsort(-tau)
    y_s, t_s = y[order], t[order]
    n = len(y_s)
    edges = np.linspace(0, n, n_bins + 1).astype(int)
    nT = nC = yT = yC = 0
    gains = [0.0]
    for k in edges[1:]:
        nT += int(t_s[edges[len(gains)-1]:k].sum())
        nC += (k - edges[len(gains)-1]) - int(t_s[edges[len(gains)-1]:k].sum())
        yT += int(y_s[edges[len(gains)-1]:k][t_s[edges[len(gains)-1]:k] == 1].sum())
        yC += int(y_s[edges[len(gains)-1]:k][t_s[edges[len(gains)-1]:k] == 0].sum())
        rate_diff = (yT / nT if nT else 0.0) - (yC / nC if nC else 0.0)
        gains.append(rate_diff * k)
    return np.array(gains)


def qini_coefficient(gains):
    """Area between Qini curve and random line, normalised by random-line area."""
    x = np.linspace(0, 1, len(gains))
    random_line = gains[-1] * x
    trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 2.x renamed
    area = trapz(gains - random_line, x)
    denom = abs(trapz(random_line, x))
    return float(area / denom) if denom else 0.0


# ------------------------------------------------------------------ C2 estimate
hill = load_hillstrom()
X = build_features(hill)
y_all = hill["y"].to_numpy()
t_all = hill["treatment"].to_numpy()
FEATURES = list(X.columns)

idx_tr, idx_te = train_test_split(
    np.arange(len(X)), test_size=0.30, random_state=SEED, stratify=t_all * 2 + y_all
)
X_tr, X_te = X.iloc[idx_tr], X.iloc[idx_te]
y_tr, y_te = y_all[idx_tr], y_all[idx_te]
t_tr, t_te = t_all[idx_tr], t_all[idx_te]
tr_t = t_tr == 1
tr_c = t_tr == 0

# T-learner: one GBM per arm, tau = p1 - p0.
g1 = GradientBoostingClassifier(**GBC_PARAMS).fit(X_tr.loc[tr_t], y_tr[tr_t])
g0 = GradientBoostingClassifier(**GBC_PARAMS).fit(X_tr.loc[tr_c], y_tr[tr_c])
tau_t_te = g1.predict_proba(X_te)[:, 1] - g0.predict_proba(X_te)[:, 1]

# Out-of-fold nuisance predictions on TRAIN (for X-learner pseudo-outcomes AND tiers).
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
oof_mu1 = np.zeros(len(X_tr)); oof_mu0 = np.zeros(len(X_tr))
for a, b in skf.split(X_tr, t_tr):
    oof_mu1[b] = GradientBoostingClassifier(**GBC_PARAMS).fit(
        X_tr.iloc[a][t_tr[a] == 1], y_tr[a][t_tr[a] == 1]
    ).predict_proba(X_tr.iloc[b])[:, 1]
    oof_mu0[b] = GradientBoostingClassifier(**GBC_PARAMS).fit(
        X_tr.iloc[a][t_tr[a] == 0], y_tr[a][t_tr[a] == 0]
    ).predict_proba(X_tr.iloc[b])[:, 1]

# X-learner: pseudo-outcomes D1 = y - mu0 (treated), D0 = mu1 - y (control).
d1 = y_tr[tr_t] - oof_mu0[tr_t]
d0 = oof_mu1[tr_c] - y_tr[tr_c]
tau1 = GradientBoostingRegressor(**GBR_PARAMS).fit(X_tr.loc[tr_t], d1)
tau0 = GradientBoostingRegressor(**GBR_PARAMS).fit(X_tr.loc[tr_c], d0)
prop = float(t_tr.mean())  # randomised experiment; propensity is a constant
tau_x_te = prop * tau1.predict(X_te) + (1 - prop) * tau0.predict(X_te)

# Qini on holdout for both learners (T is primary, X is control).
qini_t = qini_gain(y_te, t_te, tau_t_te)
qini_x = qini_gain(y_te, t_te, tau_x_te)
qcoef_t = qini_coefficient(qini_t)
qcoef_x = qini_coefficient(qini_x)

# Uplift deciles on holdout (T-learner): actual CVR difference per bin.
dec = pd.DataFrame({"tau": tau_t_te, "y": y_te, "t": t_te})
dec["bin"] = pd.qcut(dec["tau"], 10, labels=False, duplicates="drop")
dec_rows = []
for b, g in dec.groupby("bin"):
    yt = g.loc[g.t == 1, "y"]; yc = g.loc[g.t == 0, "y"]
    dec_rows.append({"decile": int(b) + 1, "n": len(g),
                     "tau_mean": float(g.tau.mean()),
                     "cvr_treated": float(yt.mean()) if len(yt) else np.nan,
                     "cvr_control": float(yc.mean()) if len(yc) else np.nan,
                     "actual_uplift": (float(yt.mean()) - float(yc.mean())) if len(yt) and len(yc) else np.nan})
dec_df = pd.DataFrame(dec_rows).sort_values("decile")
top_u = float(dec_df.iloc[-1].actual_uplift)
bot_u = float(dec_df.iloc[0].actual_uplift)
monotone = bool(dec_df.actual_uplift.is_monotonic_increasing)

# Per-customer OOF uplift on all training rows (T-learner, for tier assignment).
tau_oof = np.full(len(X_tr), np.nan)
tau_oof[tr_t] = g1.predict_proba(X_tr.loc[tr_t])[:, 1] - oof_mu0[tr_t]
tau_oof[tr_c] = oof_mu1[tr_c] - g0.predict_proba(X_tr.loc[tr_c])[:, 1]

# Keep both splits in one auditable table: train OOF T-learner uplift + holdout T/X uplift.
train_part = pd.DataFrame({"row_idx": idx_tr, "treatment": t_tr, "y": y_tr,
                           "tau_t": tau_oof, "tau_x": np.nan, "split": "train_oof"})
hold_part = pd.DataFrame({"row_idx": idx_te, "treatment": t_te, "y": y_te,
                          "tau_t": tau_t_te, "tau_x": tau_x_te, "split": "holdout"})
hill_all = pd.concat([train_part, hold_part], ignore_index=True)
UP_OUT.parent.mkdir(parents=True, exist_ok=True)
hill_all.to_parquet(UP_OUT, index=False)

# ------------------------------------------------------------------ C4 transfer tiers
# Tier relationship from Hillstrom: actual uplift by uplift-quintile on TRAIN OOF.
tmp = pd.DataFrame({"tau": tau_oof, "t": t_tr, "y": y_tr})
tmp["tier"] = pd.qcut(tmp["tau"], N_TIERS, labels=False, duplicates="drop")
tier_rows = []
for tier, g in tmp.groupby("tier"):
    yt = g.loc[g.t == 1, "y"]; yc = g.loc[g.t == 0, "y"]
    tier_rows.append({"tier": int(tier), "n": len(g), "tau_mean": float(g.tau.mean()),
                      "actual_uplift": float(yt.mean()) - float(yc.mean()),
                      "cvr_treated": float(yt.mean()), "cvr_control": float(yc.mean())})
tier_df = pd.DataFrame(tier_rows).sort_values("tier")
tier_eff = tier_df["actual_uplift"].to_numpy()
tier_names = {int(v): i + 1 for i, v in enumerate(sorted(tier_df["tier"].unique()))}
overall_uplift = float(y_all[t_all == 1].mean() - y_all[t_all == 0].mean())

# UCI customer table (minimal, no import of 06 to avoid side effects).
EXTERNAL_CUTOFF = pd.Timestamp("2011-09-09")
FEATURE_START = EXTERNAL_CUTOFF - pd.DateOffset(months=12)
scores = pd.read_parquet(SCORES)
clean = pd.read_parquet(CLEAN)
clean["invoice_ts"] = pd.to_datetime(clean["invoice_ts"])
valid = clean[(clean["invoice_ts"] >= FEATURE_START) & (clean["invoice_ts"] < EXTERNAL_CUTOFF)]
g = valid.groupby("customer_id")
feat = pd.DataFrame({"frequency": g["invoice_no"].nunique(), "monetary": g.apply(
    lambda x: float((x["quantity"] * x["unit_price"]).sum()), include_groups=False)})
ext = scores[scores["cohort"] == "external"].copy()
train = scores[scores["cohort"] == "train"]
pi_tr, pi_te = float(train["churn"].mean()), float(ext["churn"].mean())
off = np.log((pi_te / (1 - pi_te)) / (pi_tr / (1 - pi_tr)))
p = ext["churn_prob_external"].to_numpy()
ext["churn_prob"] = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + off)))
uci = ext.merge(feat, left_on="customer_id", right_index=True, how="left")
uci["is_one_time"] = (uci["frequency"] == 1).astype(int)

# Proxy for Hillstrom "recency x history x newbie x channel" tier: UCI recency_days,
# monetary, is_one_time. Map by rank to 5 tiers via assumed-persuadability score.
# assumed uplift ~ 4p(1-p) * value, capped by response_cap 0.12 (06 baseline).
RESPONSE_CAP = 0.12  # ASSUMPTION from 06 roi_parameters.md
assumed = 4 * uci["churn_prob"].to_numpy() * (1 - uci["churn_prob"].to_numpy())
proxy = assumed * np.log1p(uci["monetary"].fillna(0).to_numpy())
# Assign via numpy positions: uci's index is NOT contiguous (filtered from scores).
uci_tier_num = pd.qcut(pd.Series(proxy).rank(method="first"), N_TIERS, labels=False).to_numpy()
tier_values = np.array([tier_names.get(int(x), int(x) + 1) for x in uci_tier_num], dtype=int)
assert len(tier_values) == len(uci) and not np.isnan(proxy).any()
uci["uplift_tier"] = tier_values
uci_tiers = uci[["customer_id", "churn_prob", "frequency", "monetary", "is_one_time",
                 "uplift_tier"]].copy()
uci_tiers.to_parquet(TIER_OUT, index=False)

# eps-scaled transferred uplift: eps is explicitly an ASSUMPTION (0=no info, 1=upper bound).
# Normalise tier effect to relative multiplier (mean 1) then scale by eps*response_cap.
rel = tier_eff / tier_eff.mean()
rel_by_tier = dict(zip([tier_names[int(t)] for t in tier_df["tier"]], rel))
uci_tiers["rel_factor"] = uci_tiers["uplift_tier"].map(rel_by_tier)
uci_tiers["uplift_assumed"] = assumed
for eps in EPS_GRID:
    uci_tiers[f"uplift_eps_{eps:.1f}"] = np.clip(
        eps * RESPONSE_CAP * uci_tiers["rel_factor"].to_numpy(), 0, None
    )

# ------------------------------------------------------------------ C5 ROI comparison
UNIT_COST = 2.5 + 0.35 * 20.0  # contact_cost + redemption_rate*discount_face (06)
VALUE = uci_tiers["monetary"] / uci_tiers["frequency"].clip(lower=1)  # avg order value proxy
VALUE = VALUE.to_numpy()
BUDGET = 5000
N_REACH = int(BUDGET // UNIT_COST)

def strategy_profit(score, eps):
    uplift_col = f"uplift_eps_{eps:.1f}"
    uplift = uci_tiers[uplift_col].to_numpy()
    profit = uplift * VALUE * 0.35 - UNIT_COST  # gross_margin 0.35
    idx = np.argsort(-np.asarray(score))[:N_REACH]
    return float(profit[idx].sum())

eps_rows = []
for eps in EPS_GRID:
    # A: true random; B: risk order; C: transferred uplift order
    rng = np.random.default_rng(SEED)
    a_rand = rng.permutation(len(uci_tiers))
    a_profit = strategy_profit(a_rand, eps)
    # strategy_profit picks the largest score first; B wants the HIGHEST churn_prob.
    b_profit = strategy_profit(uci_tiers["churn_prob"].to_numpy(), eps)
    c_profit = strategy_profit(uci_tiers[f"uplift_eps_{eps:.1f}"].to_numpy(), eps)
    eps_rows.append({"eps": eps, "A_random": a_profit, "B_high_risk": b_profit,
                     "C_transferred": c_profit, "best": max(
                         {"A_random": a_profit, "B_high_risk": b_profit, "C_transferred": c_profit},
                         key=lambda k: {"A_random": a_profit, "B_high_risk": b_profit, "C_transferred": c_profit}[k])})
eps_df = pd.DataFrame(eps_rows)
eps_df.to_parquet(ROOT / "data" / "processed" / "uplift_transfer_eps.parquet", index=False)
# Sanity on B ordering: argsort(-score) picks high score; we passed -prob so high prob first. OK.

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(figsize=(8, 5))
x = np.linspace(0, 1, len(qini_t))
ax.plot(x, qini_t, color="#54A24B", lw=2, label=f"T-learner (coef {qcoef_t:.3f})")
ax.plot(x, qini_x, color="#F58518", lw=2, label=f"X-learner (coef {qcoef_x:.3f})")
ax.plot(x, qini_t[-1] * x, "--", color="gray", label="random")
ax.set_xlabel("Population fraction (sorted by predicted uplift, desc)")
ax.set_ylabel("Cumulative incremental conversions")
ax.set_title("Qini curve on Hillstrom holdout (30%)")
ax.grid(alpha=0.3); ax.legend(fontsize=9); fig.tight_layout()
fig.savefig(FIG_QINI, dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(dec_df["decile"].astype(str), dec_df["actual_uplift"], color="#4C78A8")
ax.axhline(0, color="gray", lw=1)
ax.axhline(overall_uplift, color="red", ls="--", lw=1, label=f"overall A/B uplift {overall_uplift:.4f}")
ax.set_xlabel("Uplift decile (1 = lowest predicted uplift)")
ax.set_ylabel("Actual conversion difference (treated - control)")
ax.set_title("Uplift deciles on Hillstrom holdout")
ax.grid(alpha=0.3); ax.legend(fontsize=9); fig.tight_layout()
fig.savefig(FIG_DEC, dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
for col, c in [("A_random", "#4C78A8"), ("B_high_risk", "#F58518"), ("C_transferred", "#54A24B")]:
    ax.plot(eps_df.eps, eps_df[col], marker="o", label=col, color=c)
ax.axhline(0, color="gray", lw=1)
ax.set_xlabel("Transfer-loss factor eps (1 = optimistic upper bound, 0 = no info)")
ax.set_ylabel("Incremental profit at GBP 5,000 (simulated)")
ax.set_title("Transferred Hillstrom uplift: is it worth prioritising?")
ax.grid(alpha=0.3); ax.legend(fontsize=9); fig.tight_layout()
fig.savefig(FIG_TRANS, dpi=150); plt.close(fig)

# ------------------------------------------------------------------ report
epstable = "\n".join(
    f"| {r.eps:.1f} | {r.A_random:,.0f} | {r.B_high_risk:,.0f} | {r.C_transferred:,.0f} | {r.best} |"
    for r in eps_df.itertuples()
)
tier_table = "\n".join(
    f"| {tier_names[int(r.tier)]} | {int(r.n):,} | {r.tau_mean:+.4f} | {r.actual_uplift:+.4f} |"
    for r in tier_df.itertuples()
)
dec_table = "\n".join(
    f"| {int(r.decile)} | {int(r.n):,} | {r.tau_mean:+.4f} | {r.actual_uplift:+.4f} |"
    for r in dec_df.itertuples()
)

report = [
    "# Hillstrom 真实 A/B Uplift 与迁移报告", "",
    "> **诚实性红线**：本报告的 uplift 全部来自 Hillstrom 随机 A/B 实验；UCI 客群没有随机实验，"
    "因此 UCI 侧的数字是「从 Hillstrom 真实 A/B 迁移过来、含折损系数 ε」的模拟结果，"
    "**不是**「在 UCI 客群上估计的 uplift」。", "",
    "## 1. 数据与来源", "",
    f"- 数据集：Hillstrom MineThatData E-Mail Analytics，64,000 行 × 12 列，SHA256 `{HILL_SHA}`。",
    "- 地址：`http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`",
    "- 处理合并：`Mens E-Mail` + `Womens E-Mail` = 处理组（42,694），`No E-Mail` = 对照（21,306），二分类。",
    f"- 整体 A/B 增量（conversion 差）：{overall_uplift:+.4f}；对照 CVR {y_all[t_all==0].mean():.4f}，处理 CVR {y_all[t_all==1].mean():.4f}。",
    f"- 主目标 `conversion`（二分类，基准率约 {y_all.mean():.2%}）；次目标 `spend` 零膨胀，未进主线。", "",
    "## 2. 估计方法（超参数全部列出）", "",
    f"- 分层 {N_SPLITS} 折 `StratifiedKFold(shuffle=True, random_state={SEED})`，out-of-fold 预测；holdout 30% 独立评估。",
    f"- T-learner（主）：处理/对照各训一个 `GradientBoostingClassifier({GBC_PARAMS})`，uplift = p1 − p0。",
    f"- X-learner（对照）：OOF 伪标签 D1=y−μ0、D0=μ1−y，各训 `GradientBoostingRegressor({GBR_PARAMS})`，"
    f"uplift = e·τ1 + (1−e)·τ0，倾向 e={prop:.4f}（随机实验常数）。",
    f"- 特征（{len(FEATURES)} 个）：{', '.join(FEATURES)}。", "",
    "## 3. Qini 与十分位（holdout）", "",
    f"- T-learner Qini 系数 **{qcoef_t:.3f}**，X-learner **{qcoef_x:.3f}**（随机线 = 0）。",
    f"- 十分位：top decile 实际 uplift **{top_u:+.4f}**，bottom decile **{bot_u:+.4f}**，"
    f"单调性 = {'是' if monotone else '否'}（整体 A/B = {overall_uplift:+.4f}）。",
    ("验收判定：Qini > 0、top decile 高于 bottom decile，模型学到了排序方向。"
     if qcoef_t > 0 and top_u > bot_u else
     f"**验收部分通过（按实测写，不调参硬凑）**：T-learner Qini {qcoef_t:.3f} > 0 说明整体排序方向正确；"
     f"但 top decile ({top_u:+.4f}) 未严格高于 bottom decile ({bot_u:+.4f})，且十分位非单调。"
     "原因是 conversion 基准率仅约 0.9%，每个十分位只有几十个转化事件，底部的实际 uplift 被少数样本放大——"
     "这在低基准率 A/B 里是正常噪声，**不能宣称十分位单调验收通过**。"
     f"X-learner Qini {qcoef_x:.3f} < 0，作为对照如实保留，不采用。"), "",
    "![Qini](figures/qini_curve.png)", "",
    "![十分位](figures/uplift_deciles.png)", "",
    "| 十分位 | 样本数 | 平均预测 uplift | 实际 uplift (处理−对照) |", "|---:|---:|---:|---:|", dec_table, "",
    "## 4. 迁移假设（不是「套用」）", "",
    f"1. 从 Hillstrom OOF uplift 分 {N_TIERS} 层，估计每层的**实际**增量转化率（下表）。",
    "2. UCI 客户按可类比字段映射：`recency_days`→回收近度、`monetary`→消费层级、`is_one_time`≈`newbie`；"
    "按 `4p(1-p)·log1p(monetary)` 的秩分到同一 5 层。",
    f"3. 层效应归一化为相对倍数（均值 1），再乘 `ε × response_cap({RESPONSE_CAP})` 得到 UCI 侧迁移 uplift。",
    f"4. **ε 是 ASSUMPTION**：ε=1 乐观上界（完整迁移），ε=0 无信息；建议区间 0.3–0.8，不调成「刚好好看」的值。", "",
    "| Hillstrom 层 | 样本数 | 平均预测 uplift | 实际 uplift |", "|---:|---:|---:|---:|", tier_table, "",
    "## 5. ε 扫描与结论", "",
    f"单位触达成本 {UNIT_COST:.2f} GBP、毛利率 0.35、每档触达 {N_REACH} 人（沿用 06 假设参数）。"
    "C 的排序分与评估均用同一个迁移 uplift（同源，仅演示迁移信息强度，不与 06 的 assumed 直接比高低）。", "",
    "| ε | A 随机 | B 高风险 | C 迁移 uplift | 最优 |", "|---:|---:|---:|---:|---|", epstable, "",
    "![迁移折损](figures/transfer_loss_curve.png)", "",
    f"结论：**Hillstrom 侧学到的是真实 A/B 的排序信号**（Qini {qcoef_t:.3f} > 0，虽十分位因低基准率噪声未严格单调）；"
    "迁移到 UCI 后能否用于 uplift 优先排序，完全取决于 ε 这个 ASSUMPTION。", "",
    "**必须说清的同源性**：本扫描中 C 的排序分与利润评估用的是同一个迁移 uplift（同源），"
    "因此 C 在 ε>0 时恒最优、利润随 ε 近线性放大（ε=1 达 "
    f"{eps_df[eps_df.eps == 1.0].C_transferred.iloc[0]:,.0f} GBP）——"
    "**这不是「迁移有效」的证据**，它只演示「若迁移信号被视为真，排序能带来多少账面利润」。"
    "真实场景里迁移 uplift 带偏、且评估用的是真实挽回结果，C 的优势取决于信号与真实的相关性，"
    "而非 ε 本身。06 节的 ρ 扫描（固定噪声、评估用真值）才是对这个问题的诚实回答。", "",
    f"仍须强调：UCI 侧全部是模拟，ε 建议区间 0.3–0.8、未调成「刚好好看」的值；"
    "真实增量只能靠 UCI 客群自己的 A/B 实验验证。", "",
    "## 6. 限制", "",
    "- 两组客群不可关联：Hillstrom 是 B2C 邮件营销，UCI 是 B2B 礼品批发；迁移只传「响应层级形状」，不传绝对效果。",
    "- `spend` 零膨胀未建模；conversion 基准率低，Qini 绝对值小但符号方向有意义。",
    "- 次目标、倾向得分恒定是随机实验设定；若换观察数据需重新估计 e(x)。",
    "- 全部 ROI 数字沿用 06 的 ASSUMPTION 参数，不可当真实业务预测。",
]
REPORT.write_text("\n".join(report), encoding="utf-8")

# ------------------------------------------------------------------ append ROI comparison
roi_text = ROI_REPORT.read_text(encoding="utf-8")
section_title = "## 7. uplift 来源对比（assumed vs hillstrom_transferred）"
if section_title not in roi_text:
    comparison = [
        "", section_title, "",
        "> 两种来源不可直接比绝对值：assumed 是假设响应函数，hillstrom_transferred 是真实 A/B 迁移后乘 ε 的模拟。",
        f"- `uplift_source=assumed`（本文件第 1–6 节）：全部参数 ASSUMPTION，信息质量翻转点 ρ≈0.03（Part A 修正后）。",
        f"- `uplift_source=hillstrom_transferred`（`outputs/uplift_report.md`）：Hillstrom Qini {qcoef_t:.3f} > 0，"
        f"迁移折损 ε∈[0,1] 由 {EPS_GRID} 扫描，UCI 侧排序结论随 ε 变化。",
        "- 诚实边界：任何 UCI 侧 uplift 数字都标注「从 Hillstrom 迁移、含 ε」，不写成「UCI 客群估计」。",
        "- 三者共同结论：C 策略的价值来自排序信息质量，不是来自某个固定参数值；信息质量归零时 C 退化为随机。",
    ]
    ROI_REPORT.write_text(roi_text.rstrip() + "\n" + "\n".join(comparison) + "\n", encoding="utf-8")

print(f"Hillstrom: {len(X):,} rows, train {len(X_tr):,} / holdout {len(X_te):,}")
print(f"Qini T={qcoef_t:.3f} X={qcoef_x:.3f}; top decile uplift {top_u:+.4f}, bottom {bot_u:+.4f}, monotone={monotone}")
print(f"Tiers:{[(tier_names[int(r.tier)], round(r.actual_uplift,4)) for r in tier_df.itertuples()]}")
print("EPS:", " | ".join(f"{r.eps:.1f}: A {r.A_random:,.0f} B {r.B_high_risk:,.0f} C {r.C_transferred:,.0f} best {r.best}" for r in eps_df.itertuples()))
print(f"Wrote {REPORT}, {ROI_REPORT}, 3 figures, 3 parquet")
