# KPI 定义与口径审计

> 项目性质：个人练手项目。Owner 均为项目作者。
> **阈值依据：真实数据分位数**（2009-12 至 2011-12 月度序列 / 各月 cohort 序列的 P25、P50、P75），
> 由 `notebooks/02_eda.py` 在清洗后的 UCI 数据上实算，不再是合成阶段的演示假设。
> 单点指标（如 active cohort 90 天流失率）没有分布，改用主口径实测基线 ± 业务容差，并单独标注。

## 1. 口径审计结果

| 审计项 | 结论 | 风险 |
|---|---|---|
| 公式一致 | 当前每个指标只有一个定义，未出现同名不同公式 | 后续新增看板时必须引用本文件 |
| 数据源唯一 | 统一指向 `data/processed/uci_clean.parquet`（交易）与 `churn_labels_active.parquet`（主口径标签） | 原始 UCI 数据不入库；看板只读 parquet |
| 负责人明确 | 全部指标 owner 为项目作者（个人项目） | 无真实业务责任人，面试需说明 |
| 阈值定义 | 三项核心指标阈值按真实数据分位数重定，其余项标注为监控项或假设 | 分位数是本项目历史分布，不是行业基准；扩量前须本地实验校准 |
| 维度一致 | 月度指标粒度为 month；同期群指标粒度为 cohort_month（YYYY-MM）× cohort_index；维度仅 country | 暂不含 channel，待正式数据集补充 |
| 与 EDA 一致 | 收入指数 89.7 / M1 留存 21.0% / 90 天未活跃率 56.3%（月末快照）/ 主口径 90 天流失率 50.10% | 全部与重跑的 `eda_report.md` 逐项对齐 |

## 2. 统一 KPI 定义

| 指标 | 公式 | 数据源 | Owner | 粒度 / 维度 | Target | Warning | Critical | 当前值 | 阈值依据 |
|---|---|---|---|---|---|---|---|---|---|
| Active customers | `COUNT(DISTINCT customer_id)`，按交易月 | uci_clean | 项目作者 | month / country | 监控项，无阈值 | — | — | 614（2011-12，非完整月） | — |
| Orders | `COUNT(DISTINCT invoice_no)`，按交易月 | uci_clean | 项目作者 | month / country | 监控项，无阈值 | — | — | 776（2011-12，非完整月） | — |
| Revenue index | `月收入 / 前 3 个月平均收入 × 100`（基准期固定） | uci_clean | 项目作者 | month / country | ≥ 118.7 | 99.0 – 118.7 | < 99.0 | **89.7**（Critical） | 真实数据分位数 P75 / P25–P75 / P25 |
| Average order value index | `月客单价 / 前 3 月平均客单价 × 100` | uci_clean | 项目作者 | month / country | 监控项，无阈值 | — | — | 136.9 | — |
| **Inactive 90d rate（月末快照）** | 月末时点 `month_end − 该月及之前末单 > 90 天` 的客户占比 | uci_clean | 项目作者 | month / country | ≤ 30.7 | 30.7 – 42.7 | > 42.7 | **56.3%**（Critical） | 真实数据分位数 P25 / P25–P50 / P50（越低越好） |
| **Cohort M1 retention** | 第 1 月有交易的客户数 / cohort 初始客户数 | uci_clean | 项目作者 | cohort_month (YYYY-MM) × cohort_index | ≥ 23.7 | 17.3 – 23.7 | < 17.3 | **21.0%**（Warning，均值） | 真实数据分位数 P75 / P25–P75 / P25（越高越好） |
| Churn rate 90d（主口径） | `churn_90d=1` 客户占比，active cohort @ 2011-06-09 | churn_labels_active | 项目作者 | overall / country | ≤ 50.10% | 50.10% – 55% | > 55% | **50.10%**（n=2,625） | 单点指标无分布：主口径实测基线 + 5pp 业务容差；非分位数 |
| Uplift | 干预组留存率 − 对照组留存率 | Hillstrom 真实 A/B（外部锚定） | 项目作者 | segment | > 0 | = 0 | < 0 | 整体 +0.50pp；个体异质性不可识别 | 见 `uplift_appendix.md`；阈值沿用符号定义，非本项目分位数 |
| Incremental margin | `挽回用户 × 客单价 × 毛利率 − 干预成本` | ROI 模拟器 | 项目作者 | strategy | > 0 | = 0 | < 0 | 取决于参数假设 | ROI 框架为演示，参数是 ASSUMPTION |
| ROI | `Incremental margin / 干预总成本` | ROI 模拟器 | 项目作者 | strategy | > 1 | 0.5 – 1 | < 0.5 | 取决于参数假设 | 同上 |

## 3. 阈值解读与展示规则

- **不要用月末快照 56.3% 冒充主口径 50.10%**：前者是逐月截面描述（2011-12 非完整月），后者是 active cohort 在 2011-06-09 cutoff、90 天标签窗下的建模标签口径；看板 Tab1 展示的是后者。
- 收入指数与期末活跃客户受圣诞季影响明显，单月越过 Critical 不等于趋势恶化；判读时看 3 个月移动方向，并与 cohort 留存分开看。
- 营收类数值一律指数化（基准期 = 100）或用区间/比例表达，不展示精确金额。
- 折线图不强制从 0 起；柱状图 Y 轴必须从 0 起。
- 单张图颜色不超过 7 级；必须标注轴标签与基准线。
- 所有对外截图不得出现真实公司名、订单号、手机号或精确营收。
