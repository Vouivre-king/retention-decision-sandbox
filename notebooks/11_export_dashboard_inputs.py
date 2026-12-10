"""看板输入准备：把 05 报告里的特征重要性解析并落盘为 parquet。

05_churn_model.py 在报告里写了 XGBoost feature importance top10，但没有单独落盘。
本脚本从该报告表格解析（不重算模型、不改 churn_scores），落盘供看板 Tab2 实时读取。
raw 行数则由 data/raw 的 parquet metadata 读出，连同 valid/customers 一起落盘，
这样看板只读 data/processed 下的 parquet，不依赖合规禁区里的 raw 文件。
"""
import os
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

REPORT = ROOT / "outputs" / "churn_model_report.md"
RAW_PARQUET = ROOT / "data" / "raw" / "online_retail_ii.parquet"
CLEAN = ROOT / "data" / "processed" / "uci_clean.parquet"
OUT_IMP = ROOT / "data" / "processed" / "feature_importance.parquet"
OUT_META = ROOT / "data" / "processed" / "pipeline_summary.parquet"
OUT_AUC = ROOT / "data" / "processed" / "auc_summary.parquet"
SCORES = ROOT / "data" / "processed" / "churn_scores.parquet"


def export_importance():
    text = REPORT.read_text(encoding="utf-8")
    section = text.split("### 4.3", 1)[1]
    rows = []
    for line in section.splitlines():
        m = re.match(r"^\|\s*(\d+)\s*\|\s*([a-z_]+)\s*\|\s*([0-9.]+)\s*\|", line)
        if m:
            rows.append({"rank": int(m.group(1)), "feature": m.group(2),
                         "importance": float(m.group(3))})
    df = pd.DataFrame(rows).sort_values("rank").reset_index(drop=True)
    assert len(df) >= 10 and df["feature"].iloc[0] == "frequency", df
    df.to_parquet(OUT_IMP, index=False)
    print(f"importance rows={len(df)} top={df.iloc[0].to_dict()}")


def export_meta():
    raw = pq.ParquetFile(RAW_PARQUET).metadata.num_rows
    clean = pd.read_parquet(CLEAN, columns=["customer_id"])
    meta = pd.DataFrame([{
        "raw_rows": raw,
        "valid_rows": len(clean),
        "customers": int(clean["customer_id"].nunique()),
    }])
    assert meta.loc[0, "raw_rows"] == 1067371, meta
    assert meta.loc[0, "valid_rows"] == 776624, meta
    assert meta.loc[0, "customers"] == 5861, meta
    meta.to_parquet(OUT_META, index=False)
    print(f"meta: {meta.iloc[0].to_dict()}")


def export_auc():
    """预计算外推 AUC（整体 + 全新客户），看板只读数字，渲染路径不依赖 sklearn。

    全新客户 = external 中不属于 train 的 605 人（口径同 PROJECT_STATE §3，
    不是"不属于 full"的 351 人）。AUC 与 churn_model_report.md 一致。
    """
    from sklearn.metrics import roc_auc_score

    s = pd.read_parquet(SCORES)
    ext = s[s["cohort"] == "external"].copy()
    train_ids = set(s.loc[s["cohort"] == "train", "customer_id"])
    new = ext[~ext["customer_id"].isin(train_ids)]
    auc = pd.DataFrame([{
        "overall": float(roc_auc_score(ext["churn"], ext["churn_prob_external"])),
        "new_n": len(new),
        "new": float(roc_auc_score(new["churn"], new["churn_prob_external"])),
    }])
    assert round(auc.loc[0, "overall"], 3) == 0.767, auc
    assert int(auc.loc[0, "new_n"]) == 605, auc
    assert round(auc.loc[0, "new"], 3) == 0.639, auc
    auc.to_parquet(OUT_AUC, index=False)
    print(f"auc: {auc.iloc[0].to_dict()}")


export_importance()
export_meta()
export_auc()
