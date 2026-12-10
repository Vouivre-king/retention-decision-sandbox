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
import simulator as sim  # noqa: E402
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
    "Scenario Simulator", "Recommendations",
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


# =============================================================== Tab3
with tab3:
    st.subheader("Scenario Simulator")
    st.caption(
        "All parameters are ASSUMPTIONS. uplift is a saturating response curve, "
        "NOT a churn probability and NOT an individual-level uplift estimate. "
        "See roi_report.md / uplift_appendix.md.")
    c1, c2 = st.columns(2)
    with c1:
        budget = st.slider("Budget (GBP)", 1000, 25000, 8000, step=1000, key="budget")
        discount = st.slider("Discount face value (GBP)", 5, 60, 20, step=1, key="discount")
        redemption = st.slider("Redemption rate", 0.1, 0.7, 0.35, step=0.01, key="redemption")
    with c2:
        contact_cost = st.slider("Contact cost (GBP)", 0.5, 8.0, 2.5, step=0.1, key="contact")
        gross_margin = st.slider("Gross margin", 0.15, 0.60, 0.35, step=0.01, key="margin")
        response_cap = st.slider("Response cap (Hillstrom-anchored)", 0.005, 0.44, 0.12,
                                 step=0.005, key="cap")
    st.caption("Response-cap range [0.005, 0.44] is anchored to the real Hillstrom "
               "A/B effect; see uplift_report.md section 8. 0.12 is an ASSUMPTION demo point.")

    params = sim.default_params()
    params["discount_face"]["value"] = float(discount)
    params["redemption_rate"]["value"] = float(redemption)
    params["contact_cost"]["value"] = float(contact_cost)
    params["gross_margin"]["value"] = float(gross_margin)
    params["response_cap"]["value"] = float(response_cap)
    table = sim.customer_table()
    scenes = sim.run_scenarios(budget, table, params)

    res = pd.DataFrame([
        {"Strategy": scenes[s]["label"],
         "Incremental profit (GBP)": scenes[s]["incremental_profit"],
         "ROI": scenes[s]["roi"],
         "Reached": scenes[s]["reached"]}
        for s in sim.STRATEGIES
    ])
    st.dataframe(res.assign(
        **{"Incremental profit (GBP)": res["Incremental profit (GBP)"].map(lambda x: f"{x:,.0f}"),
           "ROI": res["ROI"].map(lambda x: f"{x:.2f}")}),
        hide_index=True, width="stretch")
    st.markdown(what_so_what(
        f"At {budget:,} GBP, C minus B profit = {scenes['c_minus_b']:,.0f} GBP.",
        "Ranking quality — not cost tuning — decides whether targeting beats dispersion."),
        unsafe_allow_html=True)

    threshold = sim.breakeven_cap(budget, params, table)
    verdict = sim.cap_verdict(response_cap, threshold)
    th_txt = f"{threshold:.4f}" if threshold is not None else "outside [0.005, 0.44]"
    if verdict == "no-go":
        verdict_line = (
            f"VERDICT: current response_cap = {response_cap:.3f} &lt; threshold {th_txt} "
            "→ NO-GO — not investing is better under current assumptions.")
    elif verdict == "go":
        verdict_line = (
            f"VERDICT: current response_cap = {response_cap:.3f} ≥ threshold {th_txt} "
            "→ GO — uplift-first (C) is feasible under current assumptions.")
    else:
        verdict_line = (
            f"VERDICT: current response_cap = {response_cap:.3f}, threshold {th_txt} "
            "→ conclusion unchanged across the whole anchored range.")
    st.markdown(
        f'<div style="background:#eff6ff;border-left:4px solid #2e6f9e;'
        f'padding:10px 14px;margin:10px 0;font-weight:600;">{verdict_line}</div>',
        unsafe_allow_html=True)
    st.markdown(what_so_what(
        f"C profit {scenes['C_uplift_first']['incremental_profit']:,.0f} GBP "
        f"({'&gt;' if scenes['c_better_than_nothing'] else '≤'} 0).",
        "Cross the threshold with the cap slider to see the decision flip in real time."),
        unsafe_allow_html=True)


# =============================================================== Tab4
with tab4:
    st.markdown(
        '<div style="background:#fff7ed;border:1px solid #fdba74;border-radius:8px;'
        'padding:10px 14px;color:#9a3412;font-size:0.9em;">'
        '<b>Disclaimer</b>: Illustrative list generated from a portfolio project. '
        'Not for real outreach.</div>',
        unsafe_allow_html=True)
    st.subheader("Recommended contact list")
    # 目标触达人数默认 = 预算 / 单人触达成本（用 Tab3 的当前预算与成本参数）
    default_reach = int(budget // sim.unit_cost(params))
    target_reach = st.number_input("Target reach (customers)", min_value=1,
                                   max_value=5000, value=default_reach, step=50,
                                   key="target_reach")
    rec = sim.recommendation_table(params, target_reach)
    st.caption(f"{len(rec):,} illustrative contacts. customer_id is a 6-digit "
               "one-way hash — no real IDs leave this app.")

    if verdict == "no-go":
        st.markdown(
            '<div style="background:#fef2f2;border-left:4px solid #dc2626;'
            'padding:10px 14px;margin:8px 0;font-weight:700;color:#991b1b;">'
            'NO-GO: expected profit negative under current assumptions. '
            'The list below is illustrative only — do not act on it.</div>',
            unsafe_allow_html=True)

    rec_show = rec.assign(
        **{"churn_prob": rec["churn_prob"].map(lambda x: f"{x:.3f}"),
           "expected_value_gbp": rec["expected_value_gbp"].map(lambda x: f"{x:,.0f}")})
    st.dataframe(rec_show, hide_index=True, width="stretch")
    st.markdown(what_so_what(
        f"{len(rec):,} customers listed by assumed uplift; top tier = "
        f"{(rec['priority'] == 'A').sum():,}.",
        "Rule-based actions only. High risk is not the same as persuadable."),
        unsafe_allow_html=True)

    csv_bytes = sim.recommendations_csv(rec)
    st.download_button(
        "Download CSV (portfolio)", data=csv_bytes,
        file_name=f"portfolio_recommendations_{pd.Timestamp('today').date()}.csv",
        mime="text/csv", key="download_rec")

st.caption(
    "Self-initiated portfolio project. Public UCI data + synthetic intervention log. "
    "Not a production system."
)
