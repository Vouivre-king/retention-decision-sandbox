"""ROI 策略模拟器 —— 纯函数层，不依赖 streamlit / sklearn，可单测。

数学逐字复刻 notebooks/06_roi_simulator.py 与 10_response_cap_anchor.py：
uplift 是 ASSUMED（saturating，4p(1-p) 可说服性，一次性客户折损），
**不是挽回概率、不是个体级 uplift 排序**。churn 概率只用于排序，价值用
客单价 × 毛利率。参数全部 ASSUMPTION，response_cap 区间 [0.005, 0.44]
是 Hillstrom 真实 A/B 效应的外部锚定（见 uplift_report.md 第 8 节）。

本模块只读 data/processed 下的 parquet，不写任何文件，不产生 UI 副作用。
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

SEED = 20261210
RESPONSE_SHAPE = "saturating"
EXTERNAL_CUTOFF = pd.Timestamp("2011-09-09")
STRATEGIES = ("A_all", "B_high_risk", "C_uplift_first")
STRATEGY_LABELS = {
    "A_all": "A · Contact all",
    "B_high_risk": "B · High-risk only",
    "C_uplift_first": "C · Uplift-first",
}

# 来自 06/10，全部 ASSUMPTION；response_cap 的 range 用 Hillstrom 锚定区间
DEFAULT_PARAMS = {
    "discount_face": {"value": 20.0, "range": [5.0, 60.0]},
    "redemption_rate": {"value": 0.35, "range": [0.10, 0.70]},
    "contact_cost": {"value": 2.5, "range": [0.5, 8.0]},
    "gross_margin": {"value": 0.35, "range": [0.15, 0.60]},
    "response_cap": {"value": 0.12, "range": [0.005, 0.44]},
    "saturation_k": {"value": 2.5},
    "offer_intensity": {"value": 0.60},
    "one_time_multiplier": {"value": 0.70},
    "churn_window_days": {"value": 90},
}


def default_params():
    """返回可安全修改的深拷贝，避免污染模块级 DEFAULT_PARAMS。"""
    return {k: dict(v) for k, v in DEFAULT_PARAMS.items()}


@lru_cache(maxsize=1)
def customer_table():
    """评估客群 = external cohort（2,775 人），与 06 完全一致。

    先验校正：用 train/external 的实测流失均值算 log-odds offset，与 06 相同；
    avg_order_value 用 cutoff 前 12 个月的交易算，口径同 06 build_customer_table。
    """
    scores = pd.read_parquet(PROCESSED / "churn_scores.parquet")
    clean = pd.read_parquet(PROCESSED / "uci_clean.parquet")
    clean["invoice_ts"] = pd.to_datetime(clean["invoice_ts"])
    start = EXTERNAL_CUTOFF - pd.DateOffset(months=12)
    valid = clean[(clean["invoice_ts"] >= start) & (clean["invoice_ts"] < EXTERNAL_CUTOFF)]
    g = valid.groupby("customer_id")
    features = pd.DataFrame({
        "frequency": g["invoice_no"].nunique(),
        "monetary": g.apply(lambda x: float((x["quantity"] * x["unit_price"]).sum()), include_groups=False),
        "avg_order_value": g.apply(
            lambda x: float((x["quantity"] * x["unit_price"]).sum() / x["invoice_no"].nunique()),
            include_groups=False),
        "is_uk": (g["country"].first() == "United Kingdom").astype(int),
    })
    train = scores[scores["cohort"] == "train"]
    ext = scores[scores["cohort"] == "external"].copy()
    pi_train = float(train["churn"].mean())
    pi_test = float(ext["churn"].mean())
    offset = np.log((pi_test / (1 - pi_test)) / (pi_train / (1 - pi_train)))
    p = ext["churn_prob_external"].to_numpy()
    ext["churn_prob"] = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + offset)))
    table = ext.merge(features, left_on="customer_id", right_index=True, how="left")
    table["is_one_time"] = (table["frequency"] == 1).astype(int)
    return table.reset_index(drop=True)


def assumed_uplift(table, params):
    """增量挽回概率（ASSUMED）：4p(1-p) × saturating 强度 × 一次性折损。"""
    p = table["churn_prob"].to_numpy()
    intensity_factor = 1 - np.exp(-params["saturation_k"]["value"] * params["offer_intensity"]["value"])
    pers = 4 * p * (1 - p)
    seg = np.where(table["is_one_time"].to_numpy().astype(bool),
                   params["one_time_multiplier"]["value"], 1.0)
    window = 90.0 / params["churn_window_days"]["value"]
    return params["response_cap"]["value"] * intensity_factor * pers * seg * window


def unit_cost(params):
    """单人触达成本 = 触达成本 + 核销率 × 折扣面额。"""
    return (params["contact_cost"]["value"]
            + params["redemption_rate"]["value"] * params["discount_face"]["value"])


def _select_and_score(profit, churn_prob, budget, cost, strategy):
    """按策略排序并在预算内逐个选人，返回 (reached, total_cost, profit_sum)。"""
    if strategy == "A_all":
        idx = np.random.default_rng(SEED).permutation(len(profit))
    elif strategy == "B_high_risk":
        idx = np.argsort(-churn_prob)
    elif strategy == "C_uplift_first":
        idx = np.argsort(-profit)
    else:
        raise ValueError(strategy)
    spend = 0.0
    gained = 0.0
    reached = 0
    for i in idx:
        if spend + cost > budget:
            continue
        spend += cost
        gained += float(profit[i])
        reached += 1
    return reached, float(spend), float(gained)


def simulate(strategy, budget, table, params):
    """单策略模拟：返回增量利润 / ROI / 触达人数 / 总成本。"""
    uplift = assumed_uplift(table, params)
    value = table["avg_order_value"].to_numpy() * params["gross_margin"]["value"]
    cost = unit_cost(params)
    profit = uplift * value - cost
    reached, spend, gained = _select_and_score(
        profit, table["churn_prob"].to_numpy(), budget, cost, strategy)
    return {
        "strategy": strategy,
        "label": STRATEGY_LABELS[strategy],
        "reached": reached,
        "total_cost": spend,
        "incremental_profit": gained,
        "roi": (gained / spend) if spend > 0 else 0.0,
        "unit_cost": cost,
    }


def run_scenarios(budget, table, params):
    """三策略一次算完，附加 C−B 差与 C 是否优于不投入。"""
    out = {s: simulate(s, budget, table, params) for s in STRATEGIES}
    c_profit = out["C_uplift_first"]["incremental_profit"]
    out["c_minus_b"] = c_profit - out["B_high_risk"]["incremental_profit"]
    out["c_better_than_nothing"] = c_profit > 0
    return out


def breakeven_cap(budget, params, table=None, lo=None, hi=None):
    """求当前成本/预算下 C 利润=0 的 response_cap 阈值（二分）。

    区间默认取 Hillstrom 锚定的 [0.005, 0.44]。利润对 cap 单调递增
    （uplift ∝ cap、成本不随 cap 变），故二分有效。若上界仍不盈利返回 None，
    下界已盈利也返回 None（表示整段区间结论不变）。
    """
    table = customer_table() if table is None else table
    lo = params["response_cap"]["range"][0] if lo is None else lo
    hi = params["response_cap"]["range"][1] if hi is None else hi

    def profit_at(cap):
        p = {k: dict(v) for k, v in params.items()}
        p["response_cap"]["value"] = float(cap)
        return simulate("C_uplift_first", budget, table, p)["incremental_profit"]

    if profit_at(lo) >= 0:
        return None  # 整段都盈利
    if profit_at(hi) <= 0:
        return None  # 整段都不盈利
    for _ in range(60):
        mid = (lo + hi) / 2
        if profit_at(mid) < 0:
            lo = mid
        else:
            hi = mid
    return float((lo + hi) / 2)


def cap_verdict(cap, threshold):
    """结论行：cap 低于盈亏平衡阈值则「不投入更优」，否则「C 可行」。"""
    if threshold is None:
        return "out-of-range"
    return "go" if cap >= threshold else "no-go"


# ---------------------------------------------------------------- Tab4 建议清单
@lru_cache(maxsize=1)
def _recommendation_base():
    """双来源客户池：train 用 OOF 概率，external 用 external 概率（不校正）。

    Tab3 模拟器只用 external 且做先验校正（06 口径）；Tab4 是名单，按指令
    "训练集用 OOF、外推集用 external" 取原始概率，两者用途不同、口径不混用。
    """
    import hashlib

    scores = pd.read_parquet(PROCESSED / "churn_scores.parquet")
    clean = pd.read_parquet(PROCESSED / "uci_clean.parquet")
    clean["invoice_ts"] = pd.to_datetime(clean["invoice_ts"])
    start = EXTERNAL_CUTOFF - pd.DateOffset(months=12)
    valid = clean[(clean["invoice_ts"] >= start) & (clean["invoice_ts"] < EXTERNAL_CUTOFF)]
    g = valid.groupby("customer_id")
    features = pd.DataFrame({
        "frequency": g["invoice_no"].nunique(),
        "avg_order_value": g.apply(
            lambda x: float((x["quantity"] * x["unit_price"]).sum() / x["invoice_no"].nunique()),
            include_groups=False),
    })
    tr = scores[scores["cohort"] == "train"].copy()
    tr["churn_prob"] = tr["churn_prob_oof"]
    tr["source"] = "train"
    ex = scores[scores["cohort"] == "external"].copy()
    ex["churn_prob"] = ex["churn_prob_external"]
    ex["source"] = "external"
    both = pd.concat([tr, ex], ignore_index=True)
    both = both.merge(features, left_on="customer_id", right_index=True, how="left")
    both["is_one_time"] = (both["frequency"] == 1).astype(int)
    # 脱敏：6 位哈希，不出现真实 customer_id。6 位 hex 在 5k+ 人里有碰撞，
    # 碰撞时加 -2/-3 后缀保证唯一（仍是单向哈希，无法反推原始 ID）。
    def masked(series):
        seen = {}
        out = []
        for v in series.astype(str):
            base = hashlib.sha256(f"portfolio:{v}".encode()).hexdigest()[:6]
            seen[base] = seen.get(base, 0) + 1
            out.append(base if seen[base] == 1 else f"{base}-{seen[base]}")
        return out
    both["masked_id"] = masked(both["customer_id"])
    return both.reset_index(drop=True)


def recommendation_table(params, target_reach, discount_pct=0.10):
    """按 uplift 优先（ASSUMED profit）排序生成建议名单，行数 = target_reach。

    优先级三档：top 1/3 = A（email + coupon），中 1/3 = B（email only），
    bottom 1/3 = C（hold out）。动作与金额来自当前滑杆参数，不在页面写死。
    """
    both = _recommendation_base()
    uplift = assumed_uplift(both, params)
    value = both["avg_order_value"].to_numpy() * params["gross_margin"]["value"]
    profit = uplift * value - unit_cost(params)
    n = min(int(target_reach), len(both))
    # uplift 优先：按 assumed profit 降序选前 n 人
    idx = np.argsort(-profit)[:n]
    sel = both.iloc[idx].copy()
    sel["expected_value_gbp"] = value[idx]
    sel["assumed_profit_gbp"] = profit[idx]
    # 位置 0 = 最高 assumed profit → A；n-1 = 最低 → C
    sel["tier"] = pd.qcut(np.arange(n), 3, labels=["A", "B", "C"]).astype(str)
    discount = params["discount_face"]["value"]
    action_map = {
        "A": f"email + {discount:.0f} GBP coupon",
        "B": "email only",
        "C": "hold out",
    }
    sel["suggested_action"] = sel["tier"].map(action_map)
    reason = []
    for i, row in zip(idx, sel.itertuples(index=False)):
        risk = "high-risk" if row.churn_prob >= 0.6 else (
            "mid-risk" if row.churn_prob >= 0.35 else "low-risk")
        val = "high-value" if row.expected_value_gbp >= np.median(value) else "low-value"
        reason.append(f"{risk}, {val}")
    sel["reason"] = reason
    out = sel[["masked_id", "churn_prob", "expected_value_gbp", "tier",
               "suggested_action", "reason"]].rename(columns={
                   "masked_id": "customer_id", "tier": "priority",
                   "churn_prob": "churn_prob",
               }).reset_index(drop=True)
    return out


def recommendations_csv(table):
    """导出用 CSV（UTF-8），列顺序固定，不含原始 customer_id。"""
    return table.to_csv(index=False).encode("utf-8-sig")
