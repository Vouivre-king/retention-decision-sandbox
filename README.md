# Retention Decision Sandbox

留存决策沙盘——从业务需求到 ROI 落地的双线 BA 案例。

> 项目性质：**个人练手项目（Self-initiated project）**。非实习产出，非企业内部项目。

## 项目在做什么

围绕"有限预算下该对谁做什么留存干预"这一业务问题，交付两条线：

- **R 线（需求工程）**：BRD、干系人地图、BPMN as-is/to-be、用户故事、需求跟踪矩阵 RTM、UAT 用例
- **D 线（数据分析）**：SQL 数据准备 → EDA → churn → uplift → ROI 模拟 → Streamlit 看板 → 英文 one-pager

两条线通过 RTM 扣合：每条需求 ID 关联到分析模块、看板组件、验收标准和测试用例。

## 数据来源与合规声明

- 早期用合成数据验证 pipeline，正式案例使用 **UCI Online Retail II**；两者跑的是同一套脚本。
- `data/synthetic/` 已降级为**回归测试数据**：`synthetic_transactions.csv` 与 `generate_synthetic.py`（固定种子 20261209，纯合成），不再作为主数据源。
- **正式数据源**：UCI Online Retail II（数据集 ID 502，DOI 10.24432/C5CG6D），原始记录为 UK 非实体零售商 2009-12-01 至 2011-12-09 的交易，客户为批发商而非 C 端消费者。
- **镜像下载地址**：`https://cdn.jsdelivr.net/gh/allanvc/onlineretail2@master/data/onlineretail2.rda`。UCI 直连限流且不支持断点续传，故使用该同表再分发；**授权 CC BY 4.0**，可再分发，署名见本段。
- **校验方式**：加载时硬断言 **1,067,371 行 / 8 列**（`Invoice, StockCode, Description, Quantity, InvoiceDate, Price, CustomerID, Country`），与 UCI 官方两个 sheet（525,461 + 541,910）合计一致；行数或 schema 漂移即报错，不用改动数据。
- **原始数据不入库**：`data/raw/`、`*.rda`、`*.parquet` 均被 `.gitignore` 排除；仓库只保留加载与清洗脚本、体检与漏斗报告。
- 干预日志为合成数据，将在 README 与报告中明确标注 `synthetic`，不声称来自真实 A/B 实验。
- 仓库不包含任何真实客户数据、企业内部原始数据或个人隐私信息。
- 所有对外截图中的营收必须使用指数化（基准期 = 100）或区间/比例表达，不出现真实公司名、订单号、手机号或精确营收。
- 数据文件与配置文件已被 `.gitignore` 排除，不会上传到 GitHub。

## 目录结构

```
data/
  synthetic/           # 回归测试数据（不入库）
  raw/                 # 原始数据（不入库）
  processed/           # 清洗后数据（不入库）
notebooks/             # SQL 与 Jupyter 分析流程
requirements/          # 需求工程文档
app/                   # Streamlit 看板
outputs/               # 英文 memo、deck、简历表述
```

## 快速开始

```bash
pip install -r requirements.txt

# 1. 回归测试：重新生成合成交易数据（非主数据源）
python data/synthetic/generate_synthetic.py

# 2. 运行 SQL 数据准备
python notebooks/run_01_prep.py
```

详见 `data/data_dictionary.md` 与 `requirements/RTM.md`。

## 当前状态

- [x] 仓库骨架、合规声明、数据字典
- [x] 合成数据生成器与 SQL 数据准备
- [x] EDA 与指标口径冻结（KPI 监控 + cohort 留存 + KPI RAG 阈值）
- [ ] BRD / BPMN / 用户故事
- [ ] churn + uplift 建模
- [ ] ROI 模拟器与 Streamlit 看板
- [ ] RTM / UAT 补齐、英文 one-pager
