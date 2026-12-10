"""看板数据层：只读 data/processed 下的 parquet，所有指标实时计算，不硬编码。

合规：raw 数据不入库；pipeline_summary.parquet 由 notebooks/11 从 raw metadata
提取后落盘，看板不直接碰 data/raw。缺失文件时给出明确提示，不抛 traceback。
UI 文案用英文，注释用中文。
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

# 所有看板依赖的 parquet 及对应生成脚本，缺失时逐条提示
REQUIRED = {
    "uci_clean.parquet": "notebooks/03_clean_uci.py",
    "churn_scores.parquet": "notebooks/05_churn_model.py",
    "churn_labels_active.parquet": "notebooks/04_churn_label_audit.py",
    "churn_labels_full.parquet": "notebooks/04_churn_label_audit.py",
    "feature_importance.parquet": "notebooks/11_export_dashboard_inputs.py",
    "pipeline_summary.parquet": "notebooks/11_export_dashboard_inputs.py",
}


def check_files():
    """缺任一 parquet 就给出英文提示并 st.stop，不抛 traceback。"""
    missing = [(name, script) for name, script in REQUIRED.items()
               if not (PROCESSED / name).exists()]
    if missing:
        lines = "\n".join(
            f"- `{name}` — run `{script}` first" for name, script in missing)
        st.error(
            "Data not ready. Missing processed files:\n\n" + lines
            + "\n\nGenerate them with the notebooks above, then refresh."
        )
        st.stop()


# --------------------------------------------------------------- 原始读取（带缓存）
@st.cache_data(show_spinner=False)
def _read(name):
    return pd.read_parquet(PROCESSED / name)


def uci_clean():
    frame = _read("uci_clean.parquet").copy()
    frame["invoice_ts"] = pd.to_datetime(frame["invoice_ts"])
    frame["revenue"] = frame["quantity"] * frame["unit_price"]
    frame["month"] = frame["invoice_ts"].dt.to_period("M").dt.to_timestamp()
    return frame


def scores():
    return _read("churn_scores.parquet")


def labels_active():
    return _read("churn_labels_active.parquet")


def labels_full():
    return _read("churn_labels_full.parquet")


def feature_importance():
    return _read("feature_importance.parquet")


def pipeline_summary():
    return _read("pipeline_summary.parquet").iloc[0]


# --------------------------------------------------------------- Tab1 指标
@st.cache_data(show_spinner=False)
def monthly_kpi():
    """月度活跃客户 + 收入指数（前 3 月均值 = 100），口径同 02_eda.py。"""
    tx = uci_clean()
    monthly = (tx.groupby("month")
                 .agg(active_customers=("customer_id", "nunique"),
                      orders=("invoice_no", "nunique"),
                      revenue=("revenue", "sum"))
                 .reset_index())
    baseline = monthly["revenue"].iloc[:3].mean()
    monthly["revenue_index"] = (monthly["revenue"] / baseline * 100).round(1)
    return monthly


@st.cache_data(show_spinner=False)
def cohort_retention():
    """月度 cohort × 月龄留存矩阵，右三角按可得月份截断，口径同 02_eda.py。"""
    tx = uci_clean().dropna(subset=["customer_id"])
    first = tx.groupby("customer_id")["invoice_ts"].min().dt.to_period("M").dt.to_timestamp()
    tx = tx.assign(cohort_month=tx["customer_id"].map(first))
    tx["cohort_index"] = ((tx["month"].dt.year - tx["cohort_month"].dt.year) * 12
                          + (tx["month"].dt.month - tx["cohort_month"].dt.month))
    tx = tx[tx["cohort_index"] >= 0]
    sizes = tx.groupby("cohort_month")["customer_id"].nunique()
    counts = (tx.groupby(["cohort_month", "cohort_index"])["customer_id"]
                .nunique().unstack(fill_value=0))
    retention = counts.div(sizes, axis=0) * 100
    last = tx["month"].max()
    for cohort in retention.index:
        max_idx = (last.year - cohort.year) * 12 + (last.month - cohort.month)
        retention.loc[cohort, retention.columns > max_idx] = np.nan
    return retention


def kpi_cards():
    """四张卡片：最新月活跃、收入指数、主口径 90 天流失率、M1 平均留存。"""
    monthly = monthly_kpi()
    latest = monthly.iloc[-1]
    active = labels_active()  # 主口径：active cohort @ 2011-06-09，90 天标签窗
    retention = cohort_retention()
    m1 = retention[1].mean() if 1 in retention.columns else np.nan
    return {
        "latest_month": latest["month"].strftime("%Y-%m"),
        "active_customers": int(latest["active_customers"]),
        "revenue_index": float(latest["revenue_index"]),
        "inactive_90d_rate": float(active["churn"].mean() * 100),
        "inactive_n": len(active),
        "m1_retention": float(m1),
    }


# --------------------------------------------------------------- Tab2 指标
@st.cache_data(show_spinner=False)
def score_distributions():
    """概率分布按可得的两组着色：active(OOF) 与 external(out-of-time)。

    full cohort 比 active 多 1,697 人，其中仅 254 人有 external 概率分；
    其余无模型分，不能画出，故不谎称有 full 的概率分布。
    """
    s = scores()
    active = s.loc[s["cohort"] == "train", "churn_prob_oof"].to_numpy()
    external = s.loc[s["cohort"] == "external", "churn_prob_external"].to_numpy()
    f = labels_full()
    a = labels_active()
    train_ids = set(s.loc[s["cohort"] == "train", "customer_id"])
    return {
        "active_prob": active,
        "external_prob": external,
        "full_n": len(f),
        "active_n": len(a),
        "full_only_n": len(set(f["customer_id"]) - train_ids),
    }


@st.cache_data(show_spinner=False)
def decile_lift():
    """按 OOF 预测概率十分位，实测流失率 vs 平均流失率。"""
    s = scores()
    train = s[s["cohort"] == "train"].copy()
    train["decile"] = pd.qcut(train["churn_prob_oof"].rank(method="first"),
                              10, labels=False) + 1
    out = (train.groupby("decile")
             .agg(n=("churn", "size"), actual_churn=("churn", "mean"),
                  mean_prob=("churn_prob_oof", "mean"))
             .reset_index())
    out["baseline"] = train["churn"].mean()
    out["lift"] = out["actual_churn"] / out["baseline"]
    return out


def external_auc():
    """整体与全新客户 AUC 实时重算（全新 = external 中不属 train 的 605 人）。"""
    from sklearn.metrics import roc_auc_score
    s = scores()
    ext = s[s["cohort"] == "external"].copy()
    train_ids = set(s.loc[s["cohort"] == "train", "customer_id"])
    new = ext[~ext["customer_id"].isin(train_ids)]
    return {
        "overall": float(roc_auc_score(ext["churn"], ext["churn_prob_external"])),
        "new_n": len(new),
        "new": float(roc_auc_score(new["churn"], new["churn_prob_external"])),
    }


@st.cache_data(show_spinner=False)
def segment_table():
    """recency 档 × monetary 档：客户数、流失率、平均客单价、平均预测概率。"""
    a = labels_active().copy()
    s = scores()
    prob = s.loc[s["cohort"] == "train"].set_index("customer_id")["churn_prob_oof"]
    a["churn_prob"] = a["customer_id"].map(prob)
    # 客单价：cutoff 前 12 个月的累计金额 / 去重订单数，口径同 05 build_features
    tx = uci_clean()
    cutoff = pd.Timestamp("2011-06-09")
    start = cutoff - pd.DateOffset(months=12)
    win = tx[(tx["invoice_ts"] >= start) & (tx["invoice_ts"] < cutoff)]
    agg = win.groupby("customer_id").agg(
        monetary=("revenue", "sum"), orders=("invoice_no", "nunique"))
    a = a.merge(agg, left_on="customer_id", right_index=True, how="left")
    a["aov"] = a["monetary"] / a["orders"]
    a["recency_bucket"] = pd.cut(
        a["recency_days"], [0, 30, 60, 90, 120, 180],
        labels=["0-30d", "31-60d", "61-90d", "91-120d", "121-180d"], right=False)
    a["monetary_bucket"] = pd.qcut(
        a["monetary"].rank(method="first"), 3,
        labels=["low", "mid", "high"])
    out = (a.groupby(["recency_bucket", "monetary_bucket"], observed=True)
             .agg(customers=("customer_id", "size"),
                  churn_rate=("churn", "mean"),
                  avg_aov=("aov", "mean"),
                  avg_prob=("churn_prob", "mean"))
             .reset_index())
    return out
