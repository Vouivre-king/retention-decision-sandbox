"""External validation split by overlap with the training cohort.

PROJECT_STATE pitfall #5: 6-month and 9-month active cohorts overlap,
so the external AUC must be reported for overlapping and genuinely new customers.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "data" / "processed" / "churn_scores.parquet"
REPORT = ROOT / "outputs" / "churn_model_report.md"
ONE_PAGER = ROOT / "outputs" / "D3_one_pager.md"

scores = pd.read_parquet(SCORES)
train_ids = set(scores.loc[scores["cohort"] == "train", "customer_id"])
ext = scores[scores["cohort"] == "external"].copy()
ext["overlap_with_train"] = ext["customer_id"].isin(train_ids)

rng = np.random.default_rng(42)


def auc_ci(frame, n_boot=1000):
    y = frame["churn"].to_numpy()
    p = frame["churn_prob_external"].to_numpy()
    point = roc_auc_score(y, p)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, lo, hi


stats = {}
for name, mask in [("重叠客户", ext["overlap_with_train"]), ("全新客户", ~ext["overlap_with_train"])]:
    frame = ext[mask]
    stats[name] = {
        "n": len(frame),
        "base": frame["churn"].mean(),
        "auc": auc_ci(frame),
    }

lines = [
    "",
    "## 7. 外推集重叠客户拆分（状态文件坑 #5）",
    "",
    f"外推集 {len(ext):,} 人中，与训练集 active cohort 重叠 **{stats['重叠客户']['n']:,}** 人，全新客户 **{stats['全新客户']['n']:,}** 人。",
    "",
    "| 分组 | 人数 | 实际流失率 | XGBoost 外推 AUC [95% CI] |",
    "|---|---:|---:|---|",
]
for name, s in stats.items():
    p, lo, hi = s["auc"]
    lines.append(f"| {name} | {s['n']:,} | {s['base']:.2%} | {p:.3f} [{lo:.3f}, {hi:.3f}] |")
lines += [
    "",
    "整体外推 AUC 0.767 主要由重叠客户贡献；全新客户 AUC 0.639，仍落在 0.60–0.80 合理区间，但明显更弱。",
    "因此外推结论应表述为「在同分布老客上排序稳定，对新客排序能力有限」，不能夸大为完全独立样本的泛化验证。",
]

text = REPORT.read_text(encoding="utf-8")
if "## 7. 外推集重叠客户拆分" not in text:
    REPORT.write_text(text.rstrip() + "\n" + "\n".join(lines) + "\n", encoding="utf-8")

pager = ONE_PAGER.read_text(encoding="utf-8")
note = (
    "- **外推集拆分**：2,170 人为训练集重叠客户（AUC 0.791），605 人为全新客户（AUC 0.639）；"
    "整体 0.767 主要由老客贡献，对新客排序能力有限。"
)
if "外推集拆分" not in pager:
    marker = "## 5. 校准偏移"
    pager = pager.replace(marker, note + "\n\n" + marker)
    ONE_PAGER.write_text(pager, encoding="utf-8")

for name, s in stats.items():
    p, lo, hi = s["auc"]
    print(f"{name}: n={s['n']:,}, base={s['base']:.2%}, AUC={p:.3f} [{lo:.3f}, {hi:.3f}]")
print(f"Updated {REPORT} and {ONE_PAGER}")
