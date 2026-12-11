<!--
Recruiter-facing one-pager (English). This file is the source of truth for wording.
Do not paraphrase, reorder, or add claims. If a number changes in the repo, update it here only.
Layout/PDF/HTML rendering: see WB_NEXT_13.
-->

# Retention Decision Sandbox

### Turning a wholesaler's churn data into a budget decision — and finding where the honest answer stops

**The question.** A B2B giftware wholesaler has retention budget to spend. Three strategies compete: contact everyone, contact the highest-risk customers, or contact the customers most likely to be *persuaded*. Which one — and how much should it spend?

**What I built.** Two connected layers on 1.07M anonymised transactions (UCI Online Retail II; 776,624 valid rows, 5,861 customers):

- **A churn model** — 90-day inactivity label, active-customer cohort, time-based validation. Out-of-fold AUC 0.77; **0.64 on customers the model has never seen**, which is the number I plan against.
- **An ROI simulator** — three targeting strategies, costed end to end (contact + discount redemption), swept across budget and response assumptions.

**Four findings.**

1. **The churn rate is a function of the calendar, not the customer.** The same cohort scores 63.9% or 49.5% depending on whether its 90-day window covers Christmas. A churn figure quoted without its window is not a fact.
2. **Ranking works, and it is not just recency.** Full-model AUC 0.770 vs 0.653 for recency alone (+0.118), and the labels pass a permutation test (AUC 0.51).
3. **Indiscriminate contact destroys value.** At £5,000, expected profit is −£435 (95% CI −£899 to +£38). Doing nothing beats doing it to everyone.
4. **The decision rests on one unobservable parameter.** Uplift-first targeting beats "do nothing" only if the response cap exceeds **0.065** at £8,000 — and that threshold **rises to 0.105 at £20,000**. Scaling up demands better information, not more budget.

**The recommendation.** Pilot £5,000–8,000 on the mid-risk, higher-value segment. Do not scale until a local randomised test pins the response rate above the threshold. The simulator shows exactly where that line sits, for any budget.

**Why I stopped where I did.** I tested individual-level uplift on a real randomised email experiment (Hillstrom, 64,000 customers). The average effect is solid — conversion 0.57% → 1.07%, +0.50pp, z = 6.24 — but **who responds is not identifiable**: Qini confidence intervals include zero across three outcomes, and the externally learned direction *conflicts* with this cohort's assumption (ρ = −0.15). I report that instead of switching targets until one turns significant. What transfers is the test sequence, not the verdict.

**How it is built.** DuckDB/SQL cleaning with a full audit funnel (100% of rows accounted for), Python modelling, a Streamlit decision dashboard, and a requirements pack — BRD, BPMN process maps, user stories, a requirements traceability matrix, and a UAT pack — traced one to one against the analysis. Public data only; no client or personal data; every figure reproducible from the repo.

---

<!-- FIGURE: figures/required_signal_vs_budget.png — the "budget → required response cap" stair chart.
     Caption: "Required response quality rises with budget: £2k→0.034, £8k→0.065, £20k→0.105." -->
