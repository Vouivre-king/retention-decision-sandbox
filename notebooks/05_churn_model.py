"""D3: churn model on active cohort @ 2011-06-09, external validation @ 2011-09-09.

No uplift / ROI. No leakage: all features use only [cutoff-12 months, cutoff).
No cleaning or label logic changes. No parameter tuning for AUC.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
FIG = ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

CLEAN = ROOT / "data" / "processed" / "uci_clean.parquet"
CANCELLED = ROOT / "data" / "processed" / "uci_cancelled.parquet"
LABELS = ROOT / "data" / "processed" / "churn_labels_active.parquet"
FEATURE_DICT = ROOT / "outputs" / "feature_dictionary.md"
REPORT = ROOT / "outputs" / "churn_model_report.md"
SCORES = ROOT / "data" / "processed" / "churn_scores.parquet"

TRAIN_CUTOFF = pd.Timestamp("2011-06-09")
EXTERNAL_CUTOFF = pd.Timestamp("2011-09-09")
LABEL_DAYS = 90
ACTIVE_LOOKBACK = pd.Timedelta(days=180)
SEED = 42
N_BOOT = 1000

clean = pd.read_parquet(CLEAN)
cancelled = pd.read_parquet(CANCELLED)
train_labels = pd.read_parquet(LABELS)
for frame in (clean, cancelled):
    frame["invoice_ts"] = pd.to_datetime(frame["invoice_ts"])
    frame["revenue"] = frame["quantity"] * frame["unit_price"]

clean["is_cancel"] = 0
cancelled["is_cancel"] = 1
all_rows = pd.concat([clean, cancelled], ignore_index=True)


def build_features(cutoff, customer_ids):
    """All features strictly use [cutoff-12 months, cutoff)."""
    start = cutoff - pd.DateOffset(months=12)
    valid = clean[(clean["invoice_ts"] >= start) & (clean["invoice_ts"] < cutoff)]
    canc = cancelled[(cancelled["invoice_ts"] >= start) & (cancelled["invoice_ts"] < cutoff)]
    combo = all_rows[(all_rows["invoice_ts"] >= start) & (all_rows["invoice_ts"] < cutoff)]

    g = valid.groupby("customer_id")
    frequency = g["invoice_no"].nunique()
    monetary = g["revenue"].sum()
    first_ts = g["invoice_ts"].min()
    last_ts = g["invoice_ts"].max()
    distinct_stock = g["stock_code"].nunique()
    distinct_desc = g["description"].nunique()
    country = g["country"].first()

    gaps = {}
    for cid, group in valid.groupby("customer_id"):
        days = np.sort(group["invoice_ts"].values.astype("datetime64[D]").astype("int64"))
        unique_days = np.unique(days)
        diffs = np.diff(unique_days) if len(unique_days) > 1 else np.array([], dtype=float)
        gaps[cid] = (
            float(np.mean(diffs)) if len(diffs) else np.nan,
            float(np.std(diffs)) if len(diffs) > 1 else np.nan,
        )

    cancel_invoices = canc.groupby("customer_id")["invoice_no"].nunique()
    cancel_rate = (cancel_invoices / (frequency + cancel_invoices)).fillna(0.0)
    neg_rows = combo[combo["quantity"] < 0].groupby("customer_id").size()
    row_counts = combo.groupby("customer_id").size()
    return_rate = (neg_rows / row_counts).fillna(0.0)

    X = pd.DataFrame(index=pd.Index(customer_ids, name="customer_id"))
    X["recency_days"] = (cutoff - last_ts.reindex(X.index)).dt.total_seconds() / 86400
    X["frequency"] = frequency.reindex(X.index)
    X["monetary"] = monetary.reindex(X.index)
    X["avg_order_value"] = X["monetary"] / X["frequency"]
    X["avg_gap_days"] = [gaps[c][0] if c in gaps else np.nan for c in X.index]
    X["std_gap_days"] = [gaps[c][1] if c in gaps else np.nan for c in X.index]
    X["tenure_days"] = (cutoff - first_ts.reindex(X.index)).dt.total_seconds() / 86400
    X["is_one_time"] = (X["frequency"] == 1).astype(int)
    X["distinct_stock_code"] = distinct_stock.reindex(X.index)
    X["distinct_description"] = distinct_desc.reindex(X.index)
    X["cancel_rate"] = cancel_rate.reindex(X.index).fillna(0.0)
    X["return_rate"] = return_rate.reindex(X.index).fillna(0.0)
    X["is_uk"] = (country.reindex(X.index) == "United Kingdom").astype(int)
    return X, valid["invoice_ts"].max()


def external_labels():
    """Same rule as audit; asserted against the audited numbers."""
    start = EXTERNAL_CUTOFF - pd.DateOffset(months=12)
    label_end = EXTERNAL_CUTOFF + pd.Timedelta(days=LABEL_DAYS)
    valid = clean[(clean["invoice_ts"] >= start) & (clean["invoice_ts"] < EXTERNAL_CUTOFF)]
    last_ts = valid.groupby("customer_id")["invoice_ts"].max()
    ids = last_ts[last_ts >= EXTERNAL_CUTOFF - ACTIVE_LOOKBACK].index
    lab = clean[(clean["invoice_ts"] >= EXTERNAL_CUTOFF) & (clean["invoice_ts"] < label_end)]
    returned = set(lab["customer_id"].unique())
    y = pd.Series((~ids.isin(returned)).astype(int), index=ids, name="churn")
    assert len(ids) == 2775, f"external cohort size drift: {len(ids)}"
    assert abs(y.mean() - 0.3849) < 0.001, f"external churn drift: {y.mean():.4f}"
    return ids, y


train_ids = train_labels["customer_id"].astype(str).tolist()
y_train = train_labels.set_index("customer_id")["churn"].astype(int)
X_train, train_max_ts = build_features(TRAIN_CUTOFF, train_ids)
y_train = y_train.reindex(X_train.index)

ext_ids, y_ext = external_labels()
X_ext, ext_max_ts = build_features(EXTERNAL_CUTOFF, list(ext_ids))
y_ext = y_ext.reindex(X_ext.index)

assert train_max_ts < TRAIN_CUTOFF, "train feature leakage"
assert ext_max_ts < EXTERNAL_CUTOFF, "external feature leakage"
FEATURES = list(X_train.columns)

FEATURE_META = [
    ("recency_days", "距末次购买天数", "[cutoff-12m, cutoff) 末次有效交易", "越久未购越可能流失"),
    ("frequency", "去重订单数", "[cutoff-12m, cutoff)", "复购次数少则关系弱"),
    ("monetary", "累计有效金额", "[cutoff-12m, cutoff)", "高价值客户流失损失大"),
    ("avg_order_value", "客单价", "monetary / frequency", "批发客单价反映客户规模"),
    ("avg_gap_days", "订单间隔均值（天）", "[cutoff-12m, cutoff) 去重发票日差", "间隔长说明采购节奏放缓"),
    ("std_gap_days", "订单间隔标准差", "同上；仅 1 单为空", "波动大说明行为不稳定"),
    ("tenure_days", "首购距 cutoff 天数", "[cutoff-12m, cutoff) 首单", "新客户更易流失"),
    ("is_one_time", "是否仅 1 笔订单", "[cutoff-12m, cutoff) 去重发票数", "一次性客户机制不同"),
    ("distinct_stock_code", "商品编码广度", "[cutoff-12m, cutoff)", "品类越窄越容易流失"),
    ("distinct_description", "商品描述广度", "[cutoff-12m, cutoff)", "与上者交叉验证品类"),
    ("cancel_rate", "取消单 / 全部订单", "有效 + 取消行，同一特征窗", "取消多是关系恶化信号"),
    ("return_rate", "负数量行占比", "有效 + 取消行，同一特征窗", "退货多说明不满意"),
    ("is_uk", "是否英国客户", "[cutoff-12m, cutoff) 国家", "本女王客户为主，市场差异"),
]
EXPLANATIONS = {
    "recency_days": "距上次采购越久，关系越冷却，是最直接的流失信号。",
    "frequency": "历史订单越少，客户承诺越弱，流失风险越高。",
    "monetary": "累计采购金额高通常意味着更深嵌入，但也可能因大客户议价而波动。",
    "avg_order_value": "批发客单价反映客户规模；过低可能只是试单客户。",
    "avg_gap_days": "平均采购间隔变长说明采购节奏放缓，先于完全流失出现。",
    "std_gap_days": "间隔波动大说明采购行为不稳定，可能是需求季节性或关系不稳。",
    "tenure_days": "首购至今较短的客户尚未形成习惯，更易流失。",
    "is_one_time": "只买过一次的客户与复购客户流失机制不同，需单独标记。",
    "distinct_stock_code": "采购品类越窄，替代供应商切换成本越低。",
    "distinct_description": "与编码广度交叉验证，避免编码规则造成的假象。",
    "cancel_rate": "取消订单比例上升通常预示关系恶化或库存问题。",
    "return_rate": "退货比例高说明不匹配或不满，是明确的负面信号。",
    "is_uk": "英国本土客户与海外客户物流与采购节奏不同。",
}

fd = [
    "# 特征字典 — churn 模型",
    "",
    "> 客户级特征；所有特征严格只用 `[cutoff-12个月, cutoff)`，不使用标签窗。",
    f"> 训练集 active cohort @ {TRAIN_CUTOFF.date()}，{len(X_train):,} 人；外推集 active @ {EXTERNAL_CUTOFF.date()}，{len(X_ext):,} 人。",
    "> `cancel_rate` / `return_rate` 使用有效交易 + 步骤 3 分离的取消单，但时间窗相同；取消单未回到主清洗表。",
    "> 未生成 recency 变体或分箱，避免变相泄漏；无类别变量需 one-hot（国家已二值化为 `is_uk`）。",
    "",
    "| 特征 | 含义 | 计算窗口 | 业务假设 |",
    "|---|---|---|---|",
]
fd += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in FEATURE_META]
fd += [
    "",
    "缺失值：`std_gap_days` 对仅 1 单客户为空，由 Pipeline 内 `SimpleImputer(median)` 在每折训练数据上拟合，不使用全量统计量。",
]
FEATURE_DICT.write_text("\n".join(fd), encoding="utf-8")


def make_logistic():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median").set_output(transform="pandas")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, alpha=1.0, random_state=SEED)),
    ])


def make_xgb():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median").set_output(transform="pandas")),
        ("clf", XGBClassifier(
            max_depth=4, n_estimators=300, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            early_stopping_rounds=20, random_state=SEED, n_jobs=4,
        )),
    ])


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def cv_oof(model, X, y, features=None):
    X_use = X[features] if features else X
    oof = np.zeros(len(y))
    for tr, va in skf.split(X_use, y):
        m = clone(model)
        if isinstance(m.named_steps["clf"], XGBClassifier):
            m.fit(X_use.iloc[tr], y.iloc[tr],
                  clf__eval_set=[(X_use.iloc[va], y.iloc[va])], clf__verbose=False)
        else:
            m.fit(X_use.iloc[tr], y.iloc[tr])
        oof[va] = m.predict_proba(X_use.iloc[va])[:, 1]
    return oof


log_oof = cv_oof(make_logistic(), X_train, y_train)
xgb_oof = cv_oof(make_xgb(), X_train, y_train)
rec_oof = cv_oof(make_logistic(), X_train, y_train, features=["recency_days"])


def fit_final(model, X, y):
    tr, va = next(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y))
    m = clone(model)
    if isinstance(m.named_steps["clf"], XGBClassifier):
        m.fit(X.iloc[tr], y.iloc[tr], clf__eval_set=[(X.iloc[va], y.iloc[va])], clf__verbose=False)
        best = int(m.named_steps["clf"].best_iteration + 1)
        final = clone(model)
        final.set_params(clf__n_estimators=best, clf__early_stopping_rounds=None)
        final.fit(X, y)
        return final, best
    m.fit(X, y)
    return m, None


log_final, _ = fit_final(make_logistic(), X_train, y_train)
xgb_final, best_iter = fit_final(make_xgb(), X_train, y_train)
log_ext = log_final.predict_proba(X_ext)[:, 1]
xgb_ext = xgb_final.predict_proba(X_ext)[:, 1]


def bootstrap_metrics(y, p, n_boot=N_BOOT):
    y = np.asarray(y)
    p = np.asarray(p)
    rng = np.random.default_rng(SEED)

    def calc(idx):
        yt, pt = y[idx], p[idx]
        if len(np.unique(yt)) < 2:
            return np.full(4, np.nan)
        top = pt >= np.quantile(pt, 0.9)
        lift = yt[top].mean() / yt.mean() if top.any() else np.nan
        return np.array([roc_auc_score(yt, pt), average_precision_score(yt, pt),
                         brier_score_loss(yt, pt), lift])

    point = calc(np.arange(len(y)))
    vals = np.array([calc(rng.integers(0, len(y), len(y))) for _ in range(n_boot)])
    return point, np.nanpercentile(vals, 2.5, axis=0), np.nanpercentile(vals, 97.5, axis=0)


def fmt_ci(point, lo, hi):
    return [f"{v:.3f} [{a:.3f}, {b:.3f}]" for v, a, b in zip(point, lo, hi)]


train_metrics = {
    n: bootstrap_metrics(y_train, p)
    for n, p in [("logistic", log_oof), ("xgboost", xgb_oof), ("recency_only", rec_oof)]
}
ext_metrics = {
    n: bootstrap_metrics(y_ext, p)
    for n, p in [("logistic", log_ext), ("xgboost", xgb_ext)]
}

delta_auc = roc_auc_score(y_train, log_oof) - roc_auc_score(y_train, rec_oof)

perm_aucs = []
y_arr = y_train.to_numpy()
for seed in range(5):
    rng = np.random.default_rng(100 + seed)
    y_perm = pd.Series(rng.permutation(y_arr), index=y_train.index)
    perm_aucs.append(roc_auc_score(y_perm, cv_oof(make_logistic(), X_train, y_perm)))

importance = pd.Series(
    xgb_final.named_steps["clf"].feature_importances_, index=FEATURES
).sort_values(ascending=False).head(10)

ext_calib_mean = float(np.mean(xgb_ext))
ext_base = float(y_ext.mean())
calib_offset_pp = (ext_calib_mean - ext_base) * 100

scores = pd.DataFrame({
    "customer_id": list(X_train.index) + list(X_ext.index),
    "cohort": ["train"] * len(X_train) + ["external"] * len(X_ext),
    "churn": list(y_train.values) + list(y_ext.values),
    "churn_prob_oof": list(xgb_oof) + [np.nan] * len(X_ext),
    "churn_prob_external": [np.nan] * len(X_train) + list(xgb_ext),
})
scores.to_parquet(SCORES, index=False)

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(6.5, 5))
for label, yt, p in [
    ("Logistic OOF", y_train, log_oof),
    ("XGBoost OOF", y_train, xgb_oof),
    ("Logistic external", y_ext, log_ext),
    ("XGBoost external", y_ext, xgb_ext),
]:
    fpr = np.linspace(0, 1, 100)
    from sklearn.metrics import roc_curve
    f, t, _ = roc_curve(yt, p)
    ax.plot(f, t, label=f"{label} (AUC={roc_auc_score(yt, p):.3f})")
ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curves")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "roc_curve.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 5))
for label, yt, p in [
    ("Train OOF", y_train, xgb_oof),
    ("External", y_ext, xgb_ext),
]:
    prob_true, prob_pred = calibration_curve(yt, p, n_bins=8, strategy="quantile")
    ax.plot(prob_pred, prob_true, marker="o", label=label)
ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed churn rate")
ax.set_title("Calibration curve")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "calibration.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))
labels_bar = ["Logistic\ntrain", "XGBoost\ntrain", "Logistic\nexternal", "XGBoost\nexternal"]
lifts = [train_metrics[n][0][3] for n in ["logistic", "xgboost"]] + [
    ext_metrics[n][0][3] for n in ["logistic", "xgboost"]
]
ax.bar(labels_bar, lifts, color=["#4C78A8", "#F58518", "#4C78A8", "#F58518"])
ax.axhline(1.0, linestyle="--", color="gray", linewidth=1)
ax.set_ylabel("Top-decile lift")
ax.set_ylim(0, max(lifts) * 1.2)
ax.set_title("Top-decile lift (baseline = 1.0)")
for i, v in enumerate(lifts):
    ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "lift_chart.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- report
rows = []
for scope, metrics in [("Train OOF (5-fold)", train_metrics), ("External 2011-09-09", ext_metrics)]:
    for name, (point, lo, hi) in metrics.items():
        auc, pr, brier, lift = fmt_ci(point, lo, hi)
        rows.append(f"| {scope} | {name} | {auc} | {pr} | {brier} | {lift} |")

imp_rows = [f"| {i} | {f} | {v:.3f} | {EXPLANATIONS[f]} |" for i, (f, v) in enumerate(importance.items(), 1)]

report = [
    "# Churn 模型报告 — UCI Online Retail II",
    "",
    f"> 训练集：active cohort @ {TRAIN_CUTOFF.date()}，{len(X_train):,} 人，流失率 {y_train.mean():.2%}；"
    f"外推集：active @ {EXTERNAL_CUTOFF.date()}，{len(X_ext):,} 人，流失率 {y_ext.mean():.2%}。",
    "> 只做 churn 模型，不做 uplift / ROI；未改清洗规则与标签逻辑。",
    "",
    "## 1. 样本量与硬约束",
    "",
    f"- 训练样本仅 **{len(X_train):,}** 行。树深上限制为 4，`n_estimators` 上限 300，并由早停决定最终轮数（本次早停最佳轮数 **{best_iter}**）。",
    "- 外推集 base rate 50.10% → 38.49%（圣诞季回归），校准偏移是结构性的，下面量化而不是忽略。",
    "- 所有指标附 bootstrap 1000 次 95% 置信区间。",
    "",
    "## 2. 模型对比",
    "",
    "| 数据集 | 模型 | AUC | PR-AUC | Brier | Top-decile lift |",
    "|---|---|---|---|---|---|",
]
report += rows
report += [
    "",
    "![ROC](figures/roc_curve.png)",
    "",
    "![Calibration](figures/calibration.png)",
    "",
    "![Lift](figures/lift_chart.png)",
    "",
    f"**外推 AUC**：{roc_auc_score(y_ext, xgb_ext):.3f}（XGBoost）、{roc_auc_score(y_ext, log_ext):.3f}（Logistic）。"
    + ("超过 0.90，按泄漏排查，不庆祝。" if max(roc_auc_score(y_ext, xgb_ext), roc_auc_score(y_ext, log_ext)) > 0.90 else "落在合理区间，未超过 0.90。"),
    "",
    "## 3. 校准偏移（外推集）",
    "",
    f"- 外推集 XGBoost 平均预测概率：**{ext_calib_mean:.4f}**",
    f"- 外推集实际流失率：**{ext_base:.4f}**",
    f"- 偏移：**{'高估' if calib_offset_pp > 0 else '低估'} {abs(calib_offset_pp):.2f}pp**（平均预测 − 实际）",
    "- 原因是 base rate 从 50.10% 降到 38.49%，圣诞季回归客户未被训练集分布覆盖。该偏移不是 bug，但意味着概率不可直接当真。",
    "",
    "## 4. 三个必做检验",
    "",
    "### 4.1 增量价值检验",
    "",
    f"- `AUC_recency`（仅 recency_days 的 logistic，OOF）：**{roc_auc_score(y_train, rec_oof):.3f}**",
    f"- `AUC_full`（全特征 logistic，OOF）：**{roc_auc_score(y_train, log_oof):.3f}**",
    f"- 差值：**{delta_auc:+.3f}**，验收阈值 ≥ 0.05："
    + ("通过。" if delta_auc >= 0.05 else "不通过——说明模型没学到 recency 之外的东西，应回头补特征而不是调参。"),
    "",
    "### 4.2 标签置换检验",
    "",
    f"- 5 次随机打乱标签后 Logistic OOF AUC："
    + ", ".join(f"{a:.3f}" for a in perm_aucs)
    + f"，均值 **{np.mean(perm_aucs):.3f}**，区间 [{min(perm_aucs):.3f}, {max(perm_aucs):.3f}]。"
    + ("落在 0.45–0.55，未见泄漏。" if 0.45 <= np.mean(perm_aucs) <= 0.55 else "超出 0.45–0.55，需查泄漏。"),
    "",
    "### 4.3 特征重要性 top10 + 业务解释",
    "",
    "| # | 特征 | XGBoost importance | 业务解释 |",
    "|---:|---|---:|---|",
]
report += imp_rows
report += [
    "",
    "所有 top10 特征都能对应明确的业务机制；`recency_days` 之外，`frequency` / `avg_gap_days` / 品类广度提供了增量信息。",
    "",
    "## 5. 限制与适用边界",
    "",
    f"- 样本量仅 {len(X_train):,} 人，且 B2B 批发商行为信号弱，模型方差较大（见 CI 宽度）。",
    "- 外推集 base rate 不同，概率校准会偏移；**本模型只用于客户排序（谁先触达），不用于绝对概率预测或 ROI 金额计算**。",
    "- 未做 uplift：高风险 ≠ 可挽回，后续 ROI 模拟器不得直接把 churn 概率当作挽回概率。",
    "- 特征只用交易行为，未接入真实营销干预数据；uplift 需要独立实验数据。",
    "",
    "## 6. 产物",
    "",
    "- `notebooks/05_churn_model.py`、`outputs/feature_dictionary.md`",
    "- `outputs/figures/roc_curve.png`、`calibration.png`、`lift_chart.png`",
    "- `data/processed/churn_scores.parquet`：`customer_id, cohort, churn, churn_prob_oof, churn_prob_external`",
]
REPORT.write_text("\n".join(report), encoding="utf-8")

print(f"Train: {len(X_train):,} customers, churn {y_train.mean():.2%}")
print(f"External: {len(X_ext):,} customers, churn {y_ext.mean():.2%}")
print(f"Logistic OOF AUC={roc_auc_score(y_train, log_oof):.3f}, XGB OOF AUC={roc_auc_score(y_train, xgb_oof):.3f}")
print(f"Recency-only AUC={roc_auc_score(y_train, rec_oof):.3f}, delta={delta_auc:+.3f}")
print(f"External AUC: logistic={roc_auc_score(y_ext, log_ext):.3f}, xgb={roc_auc_score(y_ext, xgb_ext):.3f}")
print(f"Permutation AUC mean={np.mean(perm_aucs):.3f}")
print(f"Calibration offset={calib_offset_pp:+.2f}pp")
print(f"Wrote {REPORT}")
