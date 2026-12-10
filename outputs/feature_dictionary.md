# 特征字典 — churn 模型

> 客户级特征；所有特征严格只用 `[cutoff-12个月, cutoff)`，不使用标签窗。
> 训练集 active cohort @ 2011-06-09，2,625 人；外推集 active @ 2011-09-09，2,775 人。
> `cancel_rate` / `return_rate` 使用有效交易 + 步骤 3 分离的取消单，但时间窗相同；取消单未回到主清洗表。
> 未生成 recency 变体或分箱，避免变相泄漏；无类别变量需 one-hot（国家已二值化为 `is_uk`）。

| 特征 | 含义 | 计算窗口 | 业务假设 |
|---|---|---|---|
| recency_days | 距末次购买天数 | [cutoff-12m, cutoff) 末次有效交易 | 越久未购越可能流失 |
| frequency | 去重订单数 | [cutoff-12m, cutoff) | 复购次数少则关系弱 |
| monetary | 累计有效金额 | [cutoff-12m, cutoff) | 高价值客户流失损失大 |
| avg_order_value | 客单价 | monetary / frequency | 批发客单价反映客户规模 |
| avg_gap_days | 订单间隔均值（天） | [cutoff-12m, cutoff) 去重发票日差 | 间隔长说明采购节奏放缓 |
| std_gap_days | 订单间隔标准差 | 同上；仅 1 单为空 | 波动大说明行为不稳定 |
| tenure_days | 首购距 cutoff 天数 | [cutoff-12m, cutoff) 首单 | 新客户更易流失 |
| is_one_time | 是否仅 1 笔订单 | [cutoff-12m, cutoff) 去重发票数 | 一次性客户机制不同 |
| distinct_stock_code | 商品编码广度 | [cutoff-12m, cutoff) | 品类越窄越容易流失 |
| distinct_description | 商品描述广度 | [cutoff-12m, cutoff) | 与上者交叉验证品类 |
| cancel_rate | 取消单 / 全部订单 | 有效 + 取消行，同一特征窗 | 取消多是关系恶化信号 |
| return_rate | 负数量行占比 | 有效 + 取消行，同一特征窗 | 退货多说明不满意 |
| is_uk | 是否英国客户 | [cutoff-12m, cutoff) 国家 | 本女王客户为主，市场差异 |

缺失值：`std_gap_days` 对仅 1 单客户为空，由 Pipeline 内 `SimpleImputer(median)` 在每折训练数据上拟合，不使用全量统计量。