# KPI 定义与口径审计

> 项目性质：个人练手项目。Owner 均为项目作者。
> 阈值为演示用假设，非真实企业承诺；RAG 方向按指标性质区分（越高越好 / 越低越好）。

## 1. 口径审计结果

| 审计项 | 结论 | 风险 |
|---|---|---|
| 公式一致 | 当前每个指标只有一个定义，未出现同名不同公式 | 后续新增看板时必须引用本文件 |
| 数据源唯一 | 统一指向 `data/processed/clean_transactions.parquet` 与 `customer_features.parquet` | 合成数据，正式案例替换为 UCI 后需重新验证 |
| 负责人明确 | 全部指标 owner 为项目作者（个人项目） | 无真实业务责任人，面试需说明 |
| 阈值定义 | 已为本文件全部指标补齐 Target / Warning / Critical | 阈值为演示假设，不可当作业务承诺 |
| 维度一致 | 月度指标粒度为 month；同期群指标粒度为 cohort_month × cohort_index；维度仅 country | 暂不含 channel，待正式数据集补充 |

## 2. 统一 KPI 定义

| 指标 | 公式 | 数据源 | Owner | 粒度 / 维度 | Target | Warning | Critical | 备注 |
|---|---|---|---|---|---|---|---|---|
| Active customers | `COUNT(DISTINCT customer_id)`，按交易月 | clean_transactions | 项目作者 | month / country | 监控项，无阈值 | — | — | 当月有有效交易的去重客户 |
| Orders | `COUNT(DISTINCT invoice_no)`，按交易月 | clean_transactions | 项目作者 | month / country | 监控项，无阈值 | — | — | 剔除取消单 |
| Revenue index | `SUM(revenue) / 前 3 个月平均收入 × 100` | clean_transactions | 项目作者 | month / country | 100 | 80–100 | < 80 | 基准期固定，避免指数漂移 |
| Average order value | `SUM(revenue) / COUNT(DISTINCT invoice_no)` | clean_transactions | 项目作者 | month / country | 监控项，无阈值 | — | — | 单位：指数化金额 |
| Churn rate 90d | `COUNT(churn_90d=1) / COUNT(*)` | customer_features | 项目作者 | overall / country | ≤ 30% | 30–35% | > 35% | 越低越好；快照日 2011-12-01 |
| Inactive 90d rate | 月末快照中 `month_end - last_ts > 90` 的客户占比 | clean_transactions | 项目作者 | month / country | ≤ 30% | 30–35% | > 35% | 越低越好；仅含首单已发生的客户 |
| Cohort M1 retention | 第 1 月有交易的客户数 / cohort 初始客户数 | clean_transactions + customer_features | 项目作者 | cohort_month × cohort_index | ≥ 55% | 50–55% | < 50% | 越高越好；当前 51.3% = Warning |
| Uplift | 干预组留存率 − 对照组留存率 | 合成干预日志（待生成） | 项目作者 | segment | > 0 | = 0 | < 0 | 基于合成实验，不可当真实因果 |
| Incremental margin | `挽回用户 × 客单价 × 毛利率 − 干预成本` | ROI 模拟器 | 项目作者 | strategy | > 0 | = 0 | < 0 | 毛利率为可调假设参数 |
| ROI | `Incremental margin / 干预总成本` | ROI 模拟器 | 项目作者 | strategy | > 1 | 0.5–1 | < 0.5 | 越高越好 |

## 3. 展示规则

- 营收类数值一律指数化（基准期 = 100）或用区间/比例表达，不展示精确金额。
- 折线图不强制从 0 起；柱状图 Y 轴必须从 0 起。
- 单张图颜色不超过 7 级；必须标注轴标签与基准线。
- 所有对外截图不得出现真实公司名、订单号、手机号或精确营收。
