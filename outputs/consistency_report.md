# 全仓数字一致性检查（D8-3）

- 扫描范围：`outputs/*.md` 17 份 + `requirements/*.md` 7 份，共 24 份；容差 **0.5%**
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

合成时代遗留字面值扫描（5 个模式）：**0 有效命中**；已标注作废而豁免 2 处。

作废标注位置：RTM.md:34, RTM.md:35

（合成产物已归档至 `archive/synthetic_pipeline/`，不得在正式产物复现。）

废弃术语检查（3 项，代号 A/B/C；字面模式见 `scripts/check_consistency.py`）：**0 有效命中**；已标注废弃/非主口径而豁免 9 处。

| 代号 | 有效命中 | 豁免提及 | 状态 |
|---|---:|---:|---|
| A | 0 | 4 | PASS |
| B | 0 | 1 | PASS |
| C | 0 | 4 | PASS |

判定：未标注废弃且被当作主分析口径使用的提法才算有效命中；带「已移除 / 改为 / 不在范围 / synthetic 标注」等上下文的历史说明豁免。

豁免位置：A RTM.md:15, A RTM.md:44, A UAT_pack.md:4, A user_stories.md:44, B RTM.md:15, C BRD.md:12, C BRD.md:36, C UAT_pack.md:4, C user_stories.md:83
