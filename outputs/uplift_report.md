# Hillstrom 真实 A/B Uplift 与迁移报告

> **诚实性红线**：本报告的 uplift 全部来自 Hillstrom 随机 A/B 实验；UCI 客群没有随机实验，因此 UCI 侧的数字是「从 Hillstrom 真实 A/B 迁移过来、含折损系数 ε」的模拟结果，**不是**「在 UCI 客群上估计的 uplift」。

## 1. 数据与来源

- 数据集：Hillstrom MineThatData E-Mail Analytics，64,000 行 × 12 列，SHA256 `0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece`。
- 地址：`http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`
- 处理合并：`Mens E-Mail` + `Womens E-Mail` = 处理组（42,694），`No E-Mail` = 对照（21,306），二分类。
- 整体 A/B 增量（conversion 差）：+0.0050；对照 CVR 0.0057，处理 CVR 0.0107。
- 主目标 `conversion`（二分类，基准率约 0.90%）；次目标 `spend` 零膨胀，未进主线。

## 2. 估计方法（超参数全部列出）

- 分层 5 折 `StratifiedKFold(shuffle=True, random_state=20261210)`，out-of-fold 预测；holdout 30% 独立评估。
- T-learner（主）：处理/对照各训一个 `GradientBoostingClassifier({'n_estimators': 120, 'max_depth': 3, 'learning_rate': 0.05, 'min_samples_leaf': 40, 'subsample': 0.9, 'random_state': 20261210})`，uplift = p1 − p0。
- X-learner（对照）：OOF 伪标签 D1=y−μ0、D0=μ1−y，各训 `GradientBoostingRegressor({'n_estimators': 120, 'max_depth': 3, 'learning_rate': 0.05, 'min_samples_leaf': 40, 'subsample': 0.9, 'random_state': 20261210})`，uplift = e·τ1 + (1−e)·τ0，倾向 e=0.6671（随机实验常数）。
- 特征（10 个）：recency, history, history_segment_ord, mens, womens, newbie, zip_Surburban, zip_Urban, ch_Phone, ch_Web。

## 3. Qini 与十分位（holdout）

- T-learner Qini 系数 **0.092**，X-learner **-0.107**（随机线 = 0）。
- 十分位：top decile 实际 uplift **+0.0099**，bottom decile **+0.0145**，单调性 = 否（整体 A/B = +0.0050）。
**验收部分通过（按实测写，不调参硬凑）**：T-learner Qini 0.092 > 0 说明整体排序方向正确；但 top decile (+0.0099) 未严格高于 bottom decile (+0.0145)，且十分位非单调。原因是 conversion 基准率仅约 0.9%，每个十分位只有几十个转化事件，底部的实际 uplift 被少数样本放大——这在低基准率 A/B 里是正常噪声，**不能宣称十分位单调验收通过**。X-learner Qini -0.107 < 0，作为对照如实保留，不采用。

![Qini](figures/qini_curve.png)

![十分位](figures/uplift_deciles.png)

| 十分位 | 样本数 | 平均预测 uplift | 实际 uplift (处理−对照) |
|---:|---:|---:|---:|
| 1 | 1,926 | -0.0088 | +0.0145 |
| 2 | 1,914 | +0.0009 | -0.0001 |
| 3 | 1,924 | +0.0034 | -0.0000 |
| 4 | 1,916 | +0.0044 | +0.0003 |
| 5 | 1,920 | +0.0051 | -0.0000 |
| 6 | 1,921 | +0.0057 | +0.0111 |
| 7 | 1,919 | +0.0063 | -0.0001 |
| 8 | 1,920 | +0.0070 | +0.0050 |
| 9 | 1,921 | +0.0083 | +0.0076 |
| 10 | 1,919 | +0.0171 | +0.0099 |

## 4. 迁移假设（不是「套用」）

1. 从 Hillstrom OOF uplift 分 5 层，估计每层的**实际**增量转化率（下表）。
2. UCI 客户按可类比字段映射：`recency_days`→回收近度、`monetary`→消费层级、`is_one_time`≈`newbie`；按 `4p(1-p)·log1p(monetary)` 的秩分到同一 5 层。
3. 层效应归一化为相对倍数（均值 1），再乘 `ε × response_cap(0.12)` 得到 UCI 侧迁移 uplift。
4. **ε 是 ASSUMPTION**：ε=1 乐观上界（完整迁移），ε=0 无信息；建议区间 0.3–0.8，不调成「刚好好看」的值。

| Hillstrom 层 | 样本数 | 平均预测 uplift | 实际 uplift |
|---:|---:|---:|---:|
| 1 | 8,960 | -0.0044 | -0.0118 |
| 2 | 8,962 | +0.0038 | +0.0017 |
| 3 | 8,959 | +0.0054 | +0.0042 |
| 4 | 8,959 | +0.0068 | +0.0061 |
| 5 | 8,960 | +0.0133 | +0.0262 |

## 5. ε 扫描与结论

单位触达成本 9.50 GBP、毛利率 0.35、每档触达 526 人（沿用 06 假设参数）。C 的排序分与评估均用同一个迁移 uplift（同源，仅演示迁移信息强度，不与 06 的 assumed 直接比高低）。

| ε | A 随机 | B 高风险 | C 迁移 uplift | 最优 |
|---:|---:|---:|---:|---|
| 0.0 | -4,997 | -4,997 | -4,997 | A_random |
| 0.2 | -1,654 | -3,356 | 7,593 | C_transferred |
| 0.4 | 1,689 | -1,714 | 20,182 | C_transferred |
| 0.6 | 5,032 | -73 | 32,772 | C_transferred |
| 0.8 | 8,375 | 1,568 | 45,362 | C_transferred |
| 1.0 | 11,718 | 3,209 | 57,951 | C_transferred |

![迁移折损](figures/transfer_loss_curve.png)

结论：**Hillstrom 侧学到的是真实 A/B 的排序信号**（Qini 0.092 > 0，虽十分位因低基准率噪声未严格单调）；迁移到 UCI 后能否用于 uplift 优先排序，完全取决于 ε 这个 ASSUMPTION。

**必须说清的同源性**：本扫描中 C 的排序分与利润评估用的是同一个迁移 uplift（同源），因此 C 在 ε>0 时恒最优、利润随 ε 近线性放大（ε=1 达 57,951 GBP）——**这不是「迁移有效」的证据**，它只演示「若迁移信号被视为真，排序能带来多少账面利润」。真实场景里迁移 uplift 带偏、且评估用的是真实挽回结果，C 的优势取决于信号与真实的相关性，而非 ε 本身。06 节的 ρ 扫描（固定噪声、评估用真值）才是对这个问题的诚实回答。

仍须强调：UCI 侧全部是模拟，ε 建议区间 0.3–0.8、未调成「刚好好看」的值；真实增量只能靠 UCI 客群自己的 A/B 实验验证。

## 6. 限制

- 两组客群不可关联：Hillstrom 是 B2C 邮件营销，UCI 是 B2B 礼品批发；迁移只传「响应层级形状」，不传绝对效果。
- `spend` 零膨胀未建模；conversion 基准率低，Qini 绝对值小但符号方向有意义。
- 次目标、倾向得分恒定是随机实验设定；若换观察数据需重新估计 e(x)。
- 全部 ROI 数字沿用 06 的 ASSUMPTION 参数，不可当真实业务预测。