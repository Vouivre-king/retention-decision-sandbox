# 需求跟踪矩阵（RTM）— 留存决策沙盘

> 版本：Draft v0.2
> 目的：把每条业务需求（BR）→ 用户故事（US）→ 功能需求（FR）→ 分析模块 → 看板组件 → 验收标准（AC）→ 测试用例（TC）→ UAT 签收 全链挂接。
> 状态值：Pending / Ready / In Progress / Accepted / Rejected。数字指标待 D 线定稿后回填。

---

## 1. 全链追踪表

| BR | 用户故事 | FR/NFR | 需求描述 | 分析模块（D 线） | 看板组件 | 验收标准 | 测试用例 | UAT 用例 | 状态 |
|---|---|---|---|---|---|---|---|---|---|
| BR-01 | US-01 | FR-01 | 识别 90 天内可能流失客户 | 04_churn_model | Tab1 风险分布 + Top N 清单 | holdout AUC ≥ 0.75 | TC-01 | UAT-01 | Pending |
| BR-01 | US-02 | FR-04a | 风险分布 5 档可视化 | 02_eda | Tab1 分布直方图 | 切换月份 1s 内刷新 | TC-04a | UAT-01 | Pending |
| BR-02 | US-03 | FR-02 | ~~四象限分群（风险 × uplift）~~ → **改为：平均效果驱动的 ROI 框架**（个体 uplift 排序经 Hillstrom 64,000 人 A/B 验证三目标 Qini CI 全含 0，不可识别；见 `outputs/uplift_appendix.md`） | 05_uplift（ Hillstrom 迁移） | Tab3 模拟器（无个体四象限） | 不展示个体 uplift 分位数；对外只讲整体效应 conversion +0.50pp / z=6.24 | TC-02 | UAT-04 | Accepted（口径变更） |
| BR-03 | US-04 | FR-04b | 渠道/客群/月份三维拆解 | 02_eda | Tab2 分群对比 | 支持 3 个维度切换、可导出 CSV | TC-04b | UAT-03 | Pending |
| BR-04 | US-05 | FR-03 | 预算/折扣/成本 what-if | 06_roi_simulator | Tab3 参数滑杆 | 参数变动 1s 内刷新、预算不足有提示 | TC-03 | UAT-04 | Pending |
| BR-04 | US-06 | FR-05 | 三种策略 ROI 对比 | 06_roi_simulator | Tab3 策略对比表 | 全量/高风险/仅可挽回三策略并列、标注"模拟估算" | TC-05 | UAT-04 | Pending |
| BR-05 | US-07 | NFR-01 | 脱敏与指数化 | 全局 | 全看板 | 无真实订单号/客户名/精确营收 | TC-06 | UAT-05 | Pending |
| BR-05 | US-07 | NFR-02 | 数据来源可追溯 | README / 数据字典 | 关于页 | README 标注 UCI 公开集 + 已归档的合成 pipeline 仅作回归测试 | TC-07 | UAT-05 | Pending |

## 2. 需求覆盖检查（Coverage）

- BR-01~05 全部有 ≥1 条 FR 挂接 ✅
- FR-01~05 全部有 ≥1 个看板组件与 ≥1 条 TC 挂接 ✅
- NFR-01/02 为全局约束，不绑定单一组件 ✅
- **缺口**：FR-04b 的"导出 CSV"格式待 D 线定（脱敏后字段清单）。

## 3. 数字指标回填区（待 D 线定稿）

| 指标 | 目标值 | 实测值（outputs/ 定稿） | 口径 / cohort 类型 | 来源 | 回填日期 |
|---|---|---|---|---|---|
| churn holdout AUC | ≥ 0.75 | OOF 0.770（logistic）/ 外推整体 0.767 / **全新客户 0.639（部署现实）** | 5 折 CV + 时间外推；全新客户 n=605 | `churn_model_report.md` | 2026-12-11 |
| M1 平均留存率 | 50% 上下（旧 EDA 51.3% 已作废） | **21.0%**（跨 cohort 平均） | 首购后第 1 月有交易占比 | `eda_report.md` §3 | 2026-12-11 |
| 90 天流失率 | 30% 上下（旧 31.88% 已作废） | **50.10%**（主口径 active @ 2011-06-09，n=2,625）/ 63.93%（full cohort 对照）/ 49.50%（9 月窗口，圣诞季假象，不可单独引用） | 主口径 active cohort cutoff 2011-06-09；full 同 cutoff 对照；9 月仅外推参考 | `churn_label_audit.md` / `eda_report.md` | 2026-12-11 |
| 三策略 ROI 对比 | "仅可挽回"为最优 | A 全量 −£435（95% CI −£899~+£38）；B 高风险亏损（ROI −0.38）；C 沙盘 £8,000 → **+£6,838** / 842 人；breakeven cap≈0.0647 | `uplift_source=assumed`、saturating；全部为模拟估算 | `one_pager_EN.md` / `roi_report.md` | 2026-12-11 |

## 4. 变更记录

| 日期 | 版本 | 变更 | 影响范围 |
|---|---|---|---|
| 2026-12-09 | v0.1 | 初版建立（FR-01~05、NFR-01/02） | 全部需求 |
| 2026-12-09 | v0.2 | 加挂用户故事（US-01~07）与 UAT 用例（UAT-01~05），补覆盖检查与数字回填区 | 全表 |
| 2026-12-11 | v0.3 | FR-02 口径变更（四象限→平均效果驱动，Hillstrom 阴性结论）；数字回填区全部填入 outputs/ 定稿值（AUC 0.770/0.639、M1 21.0%、流失 50.10%、ROI −435/+6,838） | 第 1 节 FR-02 行、第 3 节 |
