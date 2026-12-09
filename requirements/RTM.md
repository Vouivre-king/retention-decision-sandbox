# 需求跟踪矩阵（RTM）

> 每条需求 ID 关联到分析模块、看板组件、验收标准与测试用例。
> 状态：Draft v0.1，随项目推进更新。

| Req ID | 来源 | 需求描述 | 分析模块 | 看板组件 | 验收标准 | 测试用例 | 状态 |
|---|---|---|---|---|---|---|---|
| FR-01 | BR-01 | 识别 90 天内可能流失用户 | 04_churn_model | Tab1 风险分布 | time-based holdout AUC ≥ 0.75 | TC-01 | Pending |
| FR-02 | BR-02 | 区分高风险与可挽回用户 | 05_uplift | Tab1 四象限分群 | 输出 uplift 分位数且可比 | TC-02 | Pending |
| FR-03 | BR-04 | 预算变化时实时查看 ROI | 06_roi_simulator | Tab3 参数滑杆 | 参数变动后 1 秒内刷新 | TC-03 | Pending |
| FR-04 | BR-03 | 按渠道/客群拆解干预效果 | 02_eda | Tab2 分群对比 | 支持 3 个维度切换 | TC-04 | Pending |
| FR-05 | BR-04 | 三种策略对比 | 06_roi_simulator | Tab3 策略对比 | 输出全量/高风险/uplift 三种 ROI | TC-05 | Pending |
| NFR-01 | BR-05 | 不展示真实订单号与精确营收 | 全局 | 全看板 | 全部截图无 PII，营收指数化 | TC-06 | Pending |
| NFR-02 | 合规 | 数据来源可追溯 | README / 数据字典 | 关于页 | README 明确标注合成/公开数据 | TC-07 | Pending |

## 变更记录

| 日期 | 变更 | 影响范围 |
|---|---|---|
| 2026-12-09 | 初版建立 | 全部需求 |
