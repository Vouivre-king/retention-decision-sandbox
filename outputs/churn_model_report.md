# Churn 模型报告 — UCI Online Retail II

> 训练集：active cohort @ 2011-06-09，2,625 人，流失率 50.10%；外推集：active @ 2011-09-09，2,775 人，流失率 38.49%。
> 只做 churn 模型，不做 uplift / ROI；未改清洗规则与标签逻辑。

## 1. 样本量与硬约束

- 训练样本仅 **2,625** 行。树深上限制为 4，`n_estimators` 上限 300，并由早停决定最终轮数（本次早停最佳轮数 **81**）。
- 外推集 base rate 50.10% → 38.49%（圣诞季回归），校准偏移是结构性的，下面量化而不是忽略。
- 所有指标附 bootstrap 1000 次 95% 置信区间。

## 2. 模型对比

| 数据集 | 模型 | AUC | PR-AUC | Brier | Top-decile lift |
|---|---|---|---|---|---|
| Train OOF (5-fold) | logistic | 0.770 [0.752, 0.787] | 0.733 [0.705, 0.760] | 0.193 [0.186, 0.201] | 1.556 [1.457, 1.659] |
| Train OOF (5-fold) | xgboost | 0.773 [0.755, 0.791] | 0.739 [0.711, 0.766] | 0.192 [0.185, 0.199] | 1.662 [1.547, 1.747] |
| Train OOF (5-fold) | recency_only | 0.653 [0.632, 0.673] | 0.633 [0.604, 0.662] | 0.233 [0.228, 0.237] | 1.412 [1.298, 1.513] |
| External 2011-09-09 | logistic | 0.766 [0.749, 0.783] | 0.627 [0.595, 0.661] | 0.210 [0.202, 0.218] | 1.813 [1.676, 1.956] |
| External 2011-09-09 | xgboost | 0.767 [0.751, 0.785] | 0.631 [0.601, 0.665] | 0.206 [0.198, 0.213] | 1.851 [1.722, 1.998] |

![ROC](figures/roc_curve.png)

![Calibration](figures/calibration.png)

![Lift](figures/lift_chart.png)

**外推 AUC**：0.767（XGBoost）、0.766（Logistic）。落在合理区间，未超过 0.90。

## 3. 校准偏移（外推集）

- 外推集 XGBoost 平均预测概率：**0.5100**
- 外推集实际流失率：**0.3849**
- 偏移：**高估 12.52pp**（平均预测 − 实际）
- 原因是 base rate 从 50.10% 降到 38.49%，圣诞季回归客户未被训练集分布覆盖。该偏移不是 bug，但意味着概率不可直接当真。

## 4. 三个必做检验

### 4.1 增量价值检验

- `AUC_recency`（仅 recency_days 的 logistic，OOF）：**0.653**
- `AUC_full`（全特征 logistic，OOF）：**0.770**
- 差值：**+0.118**，验收阈值 ≥ 0.05：通过。

### 4.2 标签置换检验

- 5 次随机打乱标签后 Logistic OOF AUC：0.515, 0.512, 0.494, 0.505, 0.527，均值 **0.511**，区间 [0.494, 0.527]。落在 0.45–0.55，未见泄漏。

### 4.3 特征重要性 top10 + 业务解释

| # | 特征 | XGBoost importance | 业务解释 |
|---:|---|---:|---|
| 1 | frequency | 0.459 | 历史订单越少，客户承诺越弱，流失风险越高。 |
| 2 | monetary | 0.140 | 累计采购金额高通常意味着更深嵌入，但也可能因大客户议价而波动。 |
| 3 | avg_gap_days | 0.051 | 平均采购间隔变长说明采购节奏放缓，先于完全流失出现。 |
| 4 | distinct_description | 0.049 | 与编码广度交叉验证，避免编码规则造成的假象。 |
| 5 | recency_days | 0.048 | 距上次采购越久，关系越冷却，是最直接的流失信号。 |
| 6 | tenure_days | 0.042 | 首购至今较短的客户尚未形成习惯，更易流失。 |
| 7 | distinct_stock_code | 0.039 | 采购品类越窄，替代供应商切换成本越低。 |
| 8 | std_gap_days | 0.039 | 间隔波动大说明采购行为不稳定，可能是需求季节性或关系不稳。 |
| 9 | return_rate | 0.035 | 退货比例高说明不匹配或不满，是明确的负面信号。 |
| 10 | avg_order_value | 0.035 | 批发客单价反映客户规模；过低可能只是试单客户。 |

所有 top10 特征都能对应明确的业务机制；`recency_days` 之外，`frequency` / `avg_gap_days` / 品类广度提供了增量信息。

## 5. 限制与适用边界

- 样本量仅 2,625 人，且 B2B 批发商行为信号弱，模型方差较大（见 CI 宽度）。
- 外推集 base rate 不同，概率校准会偏移；**本模型只用于客户排序（谁先触达），不用于绝对概率预测或 ROI 金额计算**。
- 未做 uplift：高风险 ≠ 可挽回，后续 ROI 模拟器不得直接把 churn 概率当作挽回概率。
- 特征只用交易行为，未接入真实营销干预数据；uplift 需要独立实验数据。

## 6. 产物

- `notebooks/05_churn_model.py`、`outputs/feature_dictionary.md`
- `outputs/figures/roc_curve.png`、`calibration.png`、`lift_chart.png`
- `data/processed/churn_scores.parquet`：`customer_id, cohort, churn, churn_prob_oof, churn_prob_external`