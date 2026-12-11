# Synthetic pipeline archive

早期合成数据仅用于验证 pipeline（固定种子 20261209），**不是分析结论**，不得被任何正式产物引用。

- `generate_synthetic.py`：合成交易生成器（回归测试用，非主数据源）。
- `eda_report_synthetic.md`：合成时代的旧 EDA 报告，保留作历史追溯；正式 EDA 见 `outputs/eda_report.md`（清洗后 UCI 数据）。

保留方式：`git mv` 归档，历史未断；运行 `git log --stat -- archive/synthetic_pipeline/` 可查迁移记录。
