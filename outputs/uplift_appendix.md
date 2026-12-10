# Uplift 附录：阴性结果该怎么对外讲（中英双语）

> 数据：Hillstrom Email Marketing 真实 A/B（n=64,000，邮件组 42,694 / 对照组 21,306）。
> 本附录由 `notebooks/10_response_cap_anchor.py` 生成；统计细节见 `uplift_report.md` 第 7、9、11 节。

## 一句话结论

**干预整体有效，但个体异质性不可识别；本项目因此采用平均效果驱动的 ROI 框架，不采用个体级 uplift 排序。可迁移的是检验方法，不是检验结论。**

## 中文（约 400 字）

**第一，干预整体有效。** Hillstrom 真实 A/B 的转化率从对照组 0.57% 升到处理组 1.07%，绝对提升 **+0.50pp**、相对提升 **+86.5%**；两比例 z = **6.24**（p < 0.001），Newcombe 95% CI 为 [+0.29pp, +0.69pp]，不含 0。平均效果证据充分——"邮件营销有没有用"这个问题有明确答案：有用。

**第二，个体异质性不可识别。** 在同一 holdout、同一 T-learner 家族上重测 visit（基准率 14.68%、事件 9,394）、conversion（0.90%、578）、spend，Qini 分别为 0.018 / 0.092 / 0.026，1,000 次 bootstrap 的 95% CI 全部含 0。事件数多约 16 倍的 visit，Qini 反而更低（0.018 < 0.092）。所以瓶颈是**信号强度**，不是样本量：现有特征不足以稳定回答"谁更值得触达"。我们按事先写死的规则停在这里，没有继续换目标试到显著——那叫 p-hacking，不叫发现。（括号内基准率与事件数为全样本 n=64,000 口径；Qini 在 30% holdout 上计算，holdout 口径见 `uplift_report.md` 第 11 节，故有 0.90% 与 0.91% 的舍入差异。）

**第三，外部学到的响应方向与本客群假设相反。** 只用 Hillstrom 结构迁移到 UCI 的秩相关为 ρ_conversion = −0.153、ρ_visit = −0.080：外部信号倾向把高流失、低客单客户排在前面，而本模拟器假设的高价值对象是中风险、高客单。方向冲突意味着不能把结论直接搬到另一个客群。

因此本项目采用**平均效果驱动**的 ROI 框架：把 response_cap 当假设参数，用 Hillstrom 真实效应给它定界，并扫描"参数落在哪个区间结论才翻转"（见 `roi_report.md` 第 8 节）。不采用个体级 uplift 排序。**可迁移的是这套检验方法——整体效应 → 异质性 → 方向一致性 → 阈值扫描；不是任何一条来自别的客群的结论。**

## English (5 paragraphs)

**1. The treatment worked on average.** In the Hillstrom randomized email experiment (n = 64,000; 42,694 treated, 21,306 control), conversion rose from 0.57% to 1.07%: an absolute 0.50 percentage-point gain and a 86.5% relative lift. The pooled two-proportion z statistic is 6.24 (p < 0.001) and the Newcombe 95% confidence interval for the difference is [+0.29pp, +0.69pp], excluding zero. The average causal effect is not in doubt.

**2. Who responds is not identifiable.** Re-testing visit, conversion and spend on the same holdout with the same T-learner family produced Qini coefficients of 0.018, 0.092 and 0.026, and all three 1,000-draw bootstrap 95% intervals include zero. Visit has roughly 16 times more positive events than conversion (9,394 vs 578) yet a *lower* Qini, so the obstacle is signal strength rather than statistical power. With the available features we cannot reliably rank customers by incremental response. We stopped at the pre-registered rule instead of switching targets until one turned significant — that would be p-hacking, not discovery. (Rates and event counts in parentheses are full-sample, n = 64,000; Qini is computed on the 30% holdout, so it rounds to 0.91% rather than 0.90% there — see section 11 of `uplift_report.md`.)

**3. The externally learned direction conflicts with our local assumption.** Mapping only the Hillstrom structure onto UCI yields rank correlations of −0.153 (conversion) and −0.080 (visit). The external signal favours high-churn, low-value customers, while the simulator's assumed persuadability peaks at mid-risk, high-value customers. A direction reversal across customer bases is a substantive warning against transporting a conclusion.

**4. The decision framework follows from those three facts.** Because the average effect is real but heterogeneity is not, we adopt an average-effect-driven ROI framework rather than an individual-level uplift ranking. The response cap remains an explicit assumption, but its plausible range is now bounded by the real external effect and stress-tested for the interval in which the decision changes (see `roi_report.md`, section 8). This is more decision-relevant than defending any single point estimate.

**5. What transfers is the method, not the verdict.** The reusable contribution is the test sequence — establish the overall effect, test heterogeneity, check directional consistency, then scan the decision threshold. The specific conclusion ("uplift-first beats no investment") does not transfer between customer bases; it has to be re-tested with a local experiment. We report the negative result rather than tuning targets until one becomes significant.
