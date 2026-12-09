# Data dictionary

## 数据来源

| 阶段 | 来源 | 性质 | 说明 |
|---|---|---|---|
| 流程验证 | `synthetic_transactions.csv` | 合成数据 | 固定种子 20261209，非真实客户 |
| 正式案例 | UCI Online Retail II | 公开数据集 | customerID 已匿名编码，后续替换 |

## 原始字段

| 字段 | 类型 | 口径 | 可用于预测 |
|---|---|---|---|
| InvoiceNo | string | 发票号，以 C 开头为取消单 | 是（仅用于识别取消） |
| StockCode | string | 商品编码 | 是 |
| Description | string | 商品描述 | 是 |
| Quantity | int | 数量，负数表示退货 | 是 |
| InvoiceDate | datetime | 交易时间 | 是 |
| UnitPrice | float | 单价 | 是 |
| CustomerID | string | 匿名客户编码，缺失则剔除 | 是 |
| Country | string | 国家/地区 | 是 |

## 清洗后字段

| 字段 | 计算口径 |
|---|---|
| revenue | Quantity × UnitPrice，仅保留 Quantity > 0 且 UnitPrice > 0 的行 |
| is_cancel | InvoiceNo 以 C 开头（清洗时已剔除） |
| first_ts | 客户首单时间 |
| last_ts | 客户末单时间 |
| order_count | 不同 InvoiceNo 数量 |
| total_revenue | 客户累计 revenue |
| avg_line_revenue | 客户平均单行 revenue |
| tenure_days | last_ts − first_ts（天） |
| cohort_month | first_ts 所在月份 |
| churn_90d | 距快照日（2011-12-01）超过 90 天无交易 = 1，否则 0 |

## 指标口径（对齐 JD2 的"指标口径对齐"要求）

| 指标 | 定义 | 备注 |
|---|---|---|
| Churn rate (90d) | churn_90d = 1 的客户占比 | 快照日固定，避免时间泄漏 |
| Uplift | 干预组留存率 − 对照组留存率 | 基于合成干预日志，标注 synthetic |
| Incremental margin | 挽回用户 × 客单价 × 毛利率 − 干预成本 | 毛利率为假设参数，可在模拟器中调整 |
| ROI | 增量利润 / 干预总成本 | 用于三种策略对比 |

> 所有指标在对外展示时使用指数化或比例表达，不展示精确营收。
