# 全仓数字一致性检查（D8-3）

- 扫描范围：`outputs/*.md`，共 17 份；容差 **0.5%**
- 实算来源：`data/processed/*.parquet`（+ `app/simulator.py` 纯函数）
- 结论：**PASS**

| 指标 | 声明值（文件:行） | 实算值 | 最大相对误差 | 是否一致 |
|---|---|---:|---:|---|
| 原始行数 | 1.06737e+06 (cleaning_funnel.md:3); 1.06737e+06 (data_health_check.md:9) | 1067371.0000 | 0.00% | PASS |
| 清洗后行数 | 776624 (churn_label_audit.md:5); 776624 (cleaning_funnel.md:3); 776624 (eda_report.md:5) 等 4 处 | 776624.0000 | 0.00% | PASS |
| 清洗后客户数 | 5861 (churn_label_audit.md:5); 5861 (one_pager_EN.md:13) | 5861.0000 | 0.00% | PASS |
| active cohort 90 天流失率（%） | 50.1 (churn_model_report.md:3); 50.1 (D3_one_pager.md:9); 50.1 (eda_report.md:18) 等 4 处 | 50.0952 | 0.01% | PASS |
| full cohort 90 天流失率（%） | 63.93 (churn_label_audit.md:9); 63.93 (story_deck_check.md:14) | 63.9287 | 0.00% | PASS |
| 9 月窗口 full 流失率（%） | 49.5 (story_deck_check.md:15) | 49.5015 | 0.00% | PASS |
| 训练 OOF AUC（XGBoost） | 0.773 (churn_model_report.md:17); 0.773 (D3_one_pager.md:23) | 0.7730 | 0.01% | PASS |
| 外推整体 AUC | 0.767 (churn_model_report.md:28) | 0.7672 | 0.03% | PASS |
| 全新客户 AUC | 0.639 (D3_one_pager.md:37) | 0.6390 | 0.01% | PASS |
| 平均 M1 留存（%） | 21 (eda_report.md:43) | 20.9930 | 0.03% | PASS |
| 最新月收入指数（前 3 月 = 100） | 89.7 (eda_report.md:43); 89.7 (kpi_definitions.md:25) | 89.7000 | 0.00% | PASS |
| 月末快照 90 天未活跃率（%） | 56.3 (eda_report.md:43); 56.3 (kpi_definitions.md:27) | 56.3000 | 0.00% | PASS |
| C 策略 8k 利润（GBP） | 6838 (roi_report.md:96); 6838 (roi_report.md:148) | 6838.2185 | 0.00% | PASS |
| 8k 盈亏平衡 response_cap | 0.065 (one_pager_EN.md:23); 0.0647 (roi_report.md:191) | 0.0647 | 0.47% | PASS |

合成时代遗留字面值扫描（5 个模式）：**0 命中**
