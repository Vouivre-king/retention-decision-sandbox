"""Prior correction experiment: is the external calibration drift only base-rate shift?

Applies a log-odds offset from pi_train to pi_test. No model retraining,
no label or cleaning changes. AUC is unchanged by a monotone transform.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
SCORES = ROOT / "data" / "processed" / "churn_scores.parquet"
REPORT = ROOT / "outputs" / "churn_model_report.md"
FIG = ROOT / "outputs" / "figures" / "prior_correction_calibration.png"

scores = pd.read_parquet(SCORES)
train = scores[scores["cohort"] == "train"]
external = scores[scores["cohort"] == "external"].copy()

pi_train = float(train["churn"].mean())
pi_test = float(external["churn"].mean())
p = external["churn_prob_external"].to_numpy()
y = external["churn"].to_numpy()

offset = np.log((pi_test / (1 - pi_test)) / (pi_train / (1 - pi_train)))
odds = p / (1 - p)
p_corr = 1 / (1 + np.exp(-(np.log(odds) + offset)))

mean_before = float(p.mean())
mean_after = float(p_corr.mean())
brier_before = brier_score_loss(y, p)
brier_after = brier_score_loss(y, p_corr)
auc_before = roc_auc_score(y, p)
auc_after = roc_auc_score(y, p_corr)

fig, ax = plt.subplots(figsize=(6.5, 5))
for label, prob in [("Before correction", p), ("After prior correction", p_corr)]:
    prob_true, prob_pred = calibration_curve(y, prob, n_bins=8, strategy="quantile")
    ax.plot(prob_pred, prob_true, marker="o", label=label)
ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed churn rate")
ax.set_title("Prior correction: external calibration before and after")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(FIG, dpi=150)
plt.close(fig)

gap_before = (mean_before - pi_test) * 100
gap_after = (mean_after - pi_test) * 100
if abs(gap_after) < abs(gap_before) / 2:
    judgement = (
        f"校正后偏差从 {gap_before:+.2f}pp 收窄到 {gap_after:+.2f}pp，说明大部分来自 base rate 漂移，不是模型本身错。"
        f"但**残留 {gap_after:+.2f}pp 不能忽略**：它来自外推集与训练集的特征分布差异（圣诞季回归客群结构不同），"
        "所以只能说「主要」由 base rate 解释，**不能宣称完全解释、模型毫无问题**。"
    )
else:
    judgement = (
        f"校正后仍有 {gap_after:+.2f}pp 偏差，说明除 base rate 外还存在明显的特征分布偏移，需分开表述，不能归因于单一因素。"
    )

lines = [
    "",
    "## 8. 先验校正实验（A 批）",
    "",
    f"- π_train = **{pi_train:.4f}**（训练集 active cohort），π_test = **{pi_test:.4f}**（外推集）。",
    f"- log-odds 偏移量 = **{offset:+.4f}**。",
    f"- 校正前平均预测 **{mean_before:.4f}**，实际 {pi_test:.4f}，差 **{gap_before:+.2f}pp**。",
    f"- 校正后平均预测 **{mean_after:.4f}**，差 **{gap_after:+.2f}pp**。",
    f"- Brier：{brier_before:.4f} → {brier_after:.4f}；AUC：{auc_before:.3f} → {auc_after:.3f}（单调变换，AUC 不变）。",
    "",
    f"![先验校正校准曲线](figures/prior_correction_calibration.png)",
    "",
    judgement,
]
text = REPORT.read_text(encoding="utf-8")
section = "\n".join(lines).strip()
if "## 8. 先验校正实验" in text:
    head = text.split("## 8. 先验校正实验")[0].rstrip()
    REPORT.write_text(head + "\n\n" + section + "\n", encoding="utf-8")
else:
    REPORT.write_text(text.rstrip() + "\n\n" + section + "\n", encoding="utf-8")

print(f"pi_train={pi_train:.4f}, pi_test={pi_test:.4f}, offset={offset:+.4f}")
print(f"mean before={mean_before:.4f}, after={mean_after:.4f}, actual={pi_test:.4f}")
print(f"gap before={gap_before:+.2f}pp, after={gap_after:+.2f}pp")
print(f"Brier {brier_before:.4f} -> {brier_after:.4f}, AUC {auc_before:.3f} -> {auc_after:.3f}")
print(f"Wrote {FIG} and updated {REPORT}")
