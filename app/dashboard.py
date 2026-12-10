"""Retention Decision Sandbox — Streamlit 入口。

第一批：骨架 + Tab1 (KPI Monitoring) + Tab2 (Risk & Segments)；Tab3/4 占位。
所有数字来自 data/processed 下的 parquet 实时计算；UI 英文，注释中文。
运行：streamlit run app/dashboard.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import BoundaryNorm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import data_loader as dl  # noqa: E402
from theme import COLORS, kpi_card, what_so_what  # noqa: E402

st.set_page_config(page_title="Retention Decision Sandbox", layout="wide")
# 用 matplotlib 自身参数替代 seaborn.set_theme，避免看板强依赖 seaborn
plt.rcParams.update({
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
})

# 缺文件时 stop，避免 traceback
dl.check_files()

# --------------------------------------------------------------- 头部（数字实时读取）
meta = dl.pipeline_summary()
st.title("Retention Decision Sandbox — UCI Online Retail II (B2B giftware wholesaler)")
st.caption(
    f"{int(meta['raw_rows']):,} raw transactions → {int(meta['valid_rows']):,} valid "
    f"→ {int(meta['customers']):,} customers"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "KPI Monitoring", "Risk & Segments",
    "Scenario Simulator (next batch)", "Recommendations (next batch)",
])


# =============================================================== Tab1
with tab1:
    k = dl.kpi_cards()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(kpi_card("Latest-month active customers", f"{k['active_customers']:,}",
                             note=k["latest_month"]), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card("Revenue index", f"{k['revenue_index']:.1f}",
                             note="first 3 months avg = 100"), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card("90-day inactive rate", f"{k['inactive_90d_rate']:.2f}", "%",
                             note=f"active cohort, n={k['inactive_n']:,}"), unsafe_allow_html=True)
    with c4:
        st.markdown(kpi_card("M1 average retention", f"{k['m1_retention']:.1f}", "%",
                             note="monthly cohorts"), unsafe_allow_html=True)

    monthly = dl.monthly_kpi()
    st.subheader("Monthly trend")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(monthly["month"], monthly["active_customers"],
                 marker="o", lw=1.8, color=COLORS["active"])
    axes[0].set_title("Active customers")
    axes[0].set_ylabel("customers")
    axes[1].plot(monthly["month"], monthly["revenue_index"],
                 marker="o", lw=1.8, color=COLORS["primary"])
    axes[1].axhline(100, ls="--", lw=1, color=COLORS["baseline"])
    axes[1].set_title("Revenue index")
    axes[1].set_ylabel("index (first 3 months = 100)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    st.pyplot(fig)
    st.markdown(what_so_what(
        f"Active customers peaked mid-series; revenue index ends at {k['revenue_index']:.1f}.",
        "Seasonal wholesale demand — do not extrapolate linearly into budget planning."),
        unsafe_allow_html=True)

    retention = dl.cohort_retention()
    st.subheader("Cohort retention heatmap")
    # 用 matplotlib imshow + annotate 替代 sns.heatmap，看板不强依赖 seaborn
    bounds = [0, 10, 20, 30, 40, 50, 70, 101]
    cmap = plt.get_cmap("Blues", len(bounds) - 1)
    norm = BoundaryNorm(bounds, cmap.N)
    fig, ax = plt.subplots(figsize=(12, 5))
    mat = np.ma.masked_invalid(retention.to_numpy(dtype=float))
    ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(retention.shape[1]), [str(c) for c in retention.columns])
    ax.set_yticks(range(retention.shape[0]), [d.strftime("%Y-%m") for d in retention.index])
    for i in range(retention.shape[0]):
        for j in range(retention.shape[1]):
            v = retention.iloc[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v >= 50 else "black")
    fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax, label="Retention %")
    ax.set_xlabel("Months since first purchase")
    ax.set_ylabel("Cohort month")
    fig.tight_layout()
    st.pyplot(fig)
    st.markdown(what_so_what(
        f"M1 retention averages {k['m1_retention']:.1f}% across cohorts.",
        "Early drop-off dominates; target the first-90-day window first."),
        unsafe_allow_html=True)

    mean_curve = retention.mean(axis=0, skipna=True)
    st.subheader("Average retention curve")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(mean_curve.index, mean_curve.values, marker="o", lw=2, color=COLORS["primary"])
    ax.set_ylim(0, 105)
    ax.set_xlabel("Months since first purchase")
    ax.set_ylabel("Average retention %")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    st.markdown(what_so_what(
        "Curve flattens after the first few months.",
        "A small retained core drives repeat value; focus on the cliff, not the tail."),
        unsafe_allow_html=True)


# =============================================================== Tab2
with tab2:
    dist = dl.score_distributions()
    aucs = dl.external_auc()
    st.markdown(
        f'<div style="background:#fff7ed;border:1px solid #fdba74;border-radius:8px;'
        f'padding:10px 14px;color:#9a3412;font-size:0.9em;">'
        f'<b>Honesty note</b>: external AUC {aucs["overall"]:.3f} is driven by returning '
        f'customers; for {aucs["new_n"]:,} new customers it drops to {aucs["new"]:.3f}. '
        f'Use the new-customer figure for deployment expectations.</div>',
        unsafe_allow_html=True)

    st.subheader("Churn probability distribution")
    fig, ax = plt.subplots(figsize=(9, 4))
    bins = np.linspace(0, 1, 31)
    ax.hist(dist["active_prob"], bins=bins, alpha=0.6, label=f"active / OOF (n={dist['active_n']:,})",
            color=COLORS["active"])
    ax.hist(dist["external_prob"], bins=bins, alpha=0.6,
            label=f"external / out-of-time (n={len(dist['external_prob']):,})",
            color=COLORS["external"])
    ax.set_xlabel("Predicted churn probability")
    ax.set_ylabel("customers")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    st.markdown(what_so_what(
        f"Full cohort has {dist['full_n']:,} customers but {dist['full_only_n']:,} "
        "extra members lack a model score.",
        "Only score-covered customers are plotted; never invent probabilities."),
        unsafe_allow_html=True)

    st.subheader("Decile lift (OOF)")
    dec = dl.decile_lift()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(dec["decile"], dec["actual_churn"], color=COLORS["active"], label="actual churn")
    ax.plot(dec["decile"], dec["mean_prob"], marker="o", color=COLORS["external"],
            label="mean predicted")
    ax.axhline(dec["baseline"].iloc[0], ls="--", color=COLORS["baseline"], label="baseline")
    ax.set_xlabel("decile (1 = lowest risk)")
    ax.set_ylabel("churn rate")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    st.markdown(what_so_what(
        f"Top decile actual churn {dec['actual_churn'].iloc[-1]:.1%} vs baseline "
        f"{dec['baseline'].iloc[0]:.1%} ({dec['lift'].iloc[-1]:.2f}x).",
        "Ranking separates risk; high risk is not the same as persuadable."),
        unsafe_allow_html=True)

    st.subheader("Feature importance (XGBoost, top 10)")
    imp = dl.feature_importance()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp["feature"][::-1], imp["importance"][::-1], color=COLORS["primary"])
    ax.set_xlabel("importance")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    st.markdown(what_so_what(
        f"'{imp['feature'].iloc[0]}' leads at {imp['importance'].iloc[0]:.3f}.",
        "Frequency dominates; no single recency-only shortcut is sufficient."),
        unsafe_allow_html=True)

    st.subheader("Segments: recency × monetary")
    seg = dl.segment_table()
    seg_show = seg.rename(columns={
        "recency_bucket": "Recency", "monetary_bucket": "Monetary",
        "customers": "Customers", "churn_rate": "Churn rate",
        "avg_aov": "Avg AOV", "avg_prob": "Avg predicted prob.",
    })
    st.dataframe(seg_show.assign(
        **{"Churn rate": seg_show["Churn rate"].map(lambda x: f"{x:.1%}"),
           "Avg AOV": seg_show["Avg AOV"].map(lambda x: f"{x:,.0f} GBP"),
           "Avg predicted prob.": seg_show["Avg predicted prob."].map(lambda x: f"{x:.3f}")}),
        hide_index=True, width="stretch")
    st.markdown(what_so_what(
        "Churn rate varies across recency and value cells.",
        "Use the cells to size a pilot, not to assume response to outreach."),
        unsafe_allow_html=True)


with tab3:
    st.info("Scenario Simulator — coming in the next batch (Tab3: parameter sliders).")
with tab4:
    st.info("Recommendations — coming in the next batch (Tab4: action list).")

st.caption(
    "Self-initiated portfolio project. Public UCI data + synthetic intervention log. "
    "Not a production system."
)
