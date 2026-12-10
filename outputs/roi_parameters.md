# ROI 模拟器参数表（全部为假设值）

> **ASSUMPTION**：本表所有参数都是演示用假设，不是估计值。ROI 数字用于演示决策逻辑，不可当作真实业务预测。
> `uplift_source = assumed`；响应形状 = `saturating`；下一批可切换为 `hillstrom_estimated`。

| 参数 | 当前值 | 单位 | 状态 | 依据 | 敏感性区间 |
|---|---:|---|---|---|---|
| discount_face | 20.0 | GBP | ASSUMPTION / 口径约束 | ASSUMPTION: B2B giftware order value anchor | 5.0 – 60.0 |
| redemption_rate | 0.35 | share | ASSUMPTION / 口径约束 | ASSUMPTION: coupon redemption placeholder | 0.1 – 0.7 |
| contact_cost | 2.5 | GBP | ASSUMPTION / 口径约束 | ASSUMPTION: email/CRM outreach cost | 0.5 – 8.0 |
| gross_margin | 0.35 | share | ASSUMPTION / 口径约束 | ASSUMPTION: wholesale gross margin | 0.15 – 0.6 |
| response_cap | 0.12 | prob | ASSUMPTION / 外部锚定 | Hillstrom 真实效应锚定区间 [0.005, 0.44]；0.12 为区间内演示点，见 `uplift_appendix.md` | 0.005 – 0.44 |
| churn_window_days | 90 | days | ASSUMPTION / 口径约束 | D-003b label window; sensitivity only | 60 – 120 |
| offer_intensity | 0.6 | 0-1 | ASSUMPTION / 口径约束 | ASSUMPTION: relative offer strength | 0.2 – 1.0 |
| threshold_intensity | 0.3 | 0-1 | ASSUMPTION / 口径约束 | ASSUMPTION: threshold shape only | 0.1 – 0.6 |
| saturation_k | 2.5 | coef | ASSUMPTION / 口径约束 | ASSUMPTION: saturating shape only | 1.0 – 5.0 |
| one_time_multiplier | 0.7 | factor | ASSUMPTION / 口径约束 | ASSUMPTION: one-time buyers less persuadable | 0.3 – 1.0 |
| top_pct | 0.2 | share | ASSUMPTION / 口径约束 | ASSUMPTION: targeted campaign size | 0.05 – 0.5 |

## 响应函数

`uplift_rate(customer, offer) = g(churn_prob, offer_intensity, segment; theta)`：
- 支持 `linear` / `threshold` / `saturating` 三种强度响应；当前用 `saturating`。
- 可挽回性权重 `4p(1-p)` 在中等风险处最高：低风险本就忠诚，极高风险可能救不回。
- 窗口因子 `90 / churn_window_days` 是 ASSUMPTION：窗口越短，干预窗口越紧、单位挽回价值越高。
- **这是增量挽回概率，不是 churn 概率**；未接入真实实验数据。
- 两个反事实选项（`linear` 强度形状、`uplift ∝ p` 线性可挽回性）仅用于解释 B 策略亏损机制，不改变基线；实测两者都未让 B 转正。