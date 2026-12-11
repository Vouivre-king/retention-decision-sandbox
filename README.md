# Retention Decision Sandbox

留存决策沙盘——从业务需求到 ROI 落地的双线 BA 案例。

> 项目性质：**个人练手项目（Self-initiated project）**。非实习产出，非企业内部项目。

## 项目在做什么

围绕"有限预算下该对谁做什么留存干预"这一业务问题，交付两条线：

- **R 线（需求工程）**：BRD、干系人地图、BPMN as-is/to-be、用户故事、需求跟踪矩阵 RTM、UAT 用例
- **D 线（数据分析）**：SQL 数据准备 → EDA → churn → uplift → ROI 模拟 → Streamlit 看板 → 英文 one-pager

两条线通过 RTM 扣合：每条需求 ID 关联到分析模块、看板组件、验收标准和测试用例。

## 数据来源与合规声明

- 早期用合成数据验证 pipeline，正式案例使用 **UCI Online Retail II**；合成时代的生成器与旧 EDA 报告已归档至 **`archive/synthetic_pipeline/`**（固定种子 20261209，纯合成，仅方法验证，**非分析结论**、不得被正式产物引用）；正式 EDA 见 `outputs/eda_report.md`。
- **正式数据源**：UCI Online Retail II（数据集 ID 502，DOI 10.24432/C5CG6D），原始记录为 UK 非实体零售商 2009-12-01 至 2011-12-09 的交易，客户为批发商而非 C 端消费者。
- **数据镜像**：UCI 直连限流且不支持断点续传，加载脚本使用同表再分发镜像 `https://cdn.jsdelivr.net/gh/allanvc/onlineretail2@master/data/onlineretail2.rda`（**CC BY 4.0**，可再分发，署名见本段）。
- **校验方式**：加载时硬断言 **1,067,371 行 / 8 列**（`Invoice, StockCode, Description, Quantity, InvoiceDate, Price, CustomerID, Country`），与 UCI 官方两个 sheet（525,461 + 541,910）合计一致；行数或 schema 漂移即报错，不用改动数据。
- 外部效应锚定使用公开 **Hillstrom MineThatData E-Mail Analytics** A/B 数据（64,000 行），下载后校验 SHA256；只用于估计平均效应与方法复核，**不声称来自本项目客群实验**。
- **原始数据不入库**：`data/raw/`、`data/processed/`、`*.rda`、`*.csv`、`*.parquet` 均被 `.gitignore` 排除；仓库只保留脚本、报告与图表。干净 clone 必须按下面 Quickstart 自行重建数据产物。
- 仓库不包含任何真实客户数据、企业内部原始数据或个人隐私信息。
- 所有对外截图中的营收必须使用指数化（基准期 = 100）或区间/比例表达，不出现真实公司名、订单号、手机号或精确营收。

## 目录结构

```
archive/synthetic_pipeline/  # 合成遗产（非分析结论，勿引用）
data/
  raw/                 # 原始公开数据（不入库，按 Quickstart 下载）
  processed/           # 清洗后数据与看板输入（不入库）
notebooks/             # 数据准备与分析脚本（编号 12 保留未用，13/14 为渲染脚本）
requirements/          # R 线需求文档（注意与 requirements.txt 不是一回事）
app/                   # Streamlit 看板
outputs/               # EDA、报告、英文 memo、deck、简历表述
scripts/               # pipeline 串联、smoke test、全仓一致性检查
```

## 快速开始

### 环境

本项目在 **Python 3.13** 下开发。先确认版本，全程使用**同一个解释器**：

```bash
python --version                       # 3.13.x 即可
python -c "import sys; print(sys.executable)"
```

Windows 上用 `python -m pip`，不要用裸 `pip`：机器上可能另有其他 Python 解释器，裸 pip 会把包装到别处，导致 `No module named ...` 的假缺失。`requirements.txt` 的 pandas 上界 `<3`：代码按 pandas 2.x 写，3.x 有破坏性变更；其余依赖同样带版本上界。

### 两行跑通（推荐）

```bash
python -m pip install -r requirements.txt
python scripts/run_pipeline.py
```

第二条会：下载并校验两份公开原始数据 → 按固定顺序跑完 8 步 → 自动执行 smoke test。每步打印「输入 → 输出 → 行数」；任一步失败即停，返回非 0 退出码。原始数据已存在且校验通过时自动跳过下载。

先看计划再决定：`python scripts/run_pipeline.py --dry-run` —— 只打印 8 个步骤的「输入 → 输出 → 预计耗时」，**不下载数据、不执行任何脚本**，退出码 0；耗时为普通笔记本粗估，实际取决于机器与网络。

### 分步执行（理解每一步）

| 步骤 | 命令 | 输入 → 输出 |
|---|---|---|
| 0. 取原始数据 | （由 `run_pipeline.py` 自动完成） | 公开镜像 → `data/raw/onlineretail2.rda` + `hillstrom_email_marketing.csv` |
| 1. UCI 加载 | `python notebooks/load_uci.py` | `.rda` → `data/raw/online_retail_ii.parquet`（1,067,371 行硬断言） |
| 2. 清洗 | `python notebooks/03_clean_uci.py` | 原始 parquet → `uci_clean.parquet` + `uci_cancelled.parquet` + `outputs/cleaning_funnel.md` |
| 3. 标签审计 | `python notebooks/04_churn_label_audit.py` | `uci_clean.parquet` → `churn_labels_active/full.parquet` + `outputs/churn_label_audit.md` |
| 4. 建模与外推拆分 | `python notebooks/05_churn_model.py`<br>`python notebooks/06_external_overlap_check.py`<br>`python notebooks/06_prior_correction.py` | 标签 + 清洗数据 → `churn_scores.parquet` + `churn_model_report.md`（§7 重叠客户拆分、§8 先验校正） |
| 5. ROI 与 uplift 诊断 | `python notebooks/06_roi_simulator.py`<br>`python notebooks/07_uplift_hillstrom.py`<br>`python notebooks/08_uplift_diagnostics.py`<br>`python notebooks/09_uplift_v2_multitarget.py` | 客户级分数 + 外部 A/B → `roi_budget_curve.parquet` + `roi_report.md` + `uplift_report.md` |
| 6. Hillstrom 锚定 | `python notebooks/10_response_cap_anchor.py` | 外部 A/B + 分数 → `response_cap_scan.parquet` + `outputs/uplift_appendix.md` |
| 7. 看板输入 | `python notebooks/11_export_dashboard_inputs.py` | 模型报告 + 原始元数据 → `auc_summary.parquet` 等 3 份 |
| 8. 验收 | `python scripts/smoke_test.py` | `data/processed/*.parquet` → 一致性报告 + 看板冒烟 PASS |

可选渲染（对外物料改动后重跑）：`python notebooks/13_render_one_pager.py`（A4 单页）、`python notebooks/14_render_story_deck.py`（5 页 deck）。编号 12 保留未用。

### 被 .gitignore 排除的产物

`data/raw/*`、`data/processed/*`、`*.parquet`、`*.csv` 均不入库，**必须在本地按上面顺序重建**。这样设计是为了合规：仓库里不出现原始数据、客户级分数或任何可回溯到真实客户的文件。

### 验收方式：跑 smoke test，不是 curl

`curl http://localhost:8512/_stcore/health` 返回 200 **只说明 Streamlit 的 HTML shell 起来了**，看板脚本要等 websocket 连接才真正执行——curl 200 是假阳性。真正的验收是 `python scripts/smoke_test.py`：

1. 先跑 `scripts/check_consistency.py`：扫描 `outputs/*.md` + `requirements/*.md`，比对关键数字与 parquet 实算（容差 0.5%）、合成遗留字面值、废弃术语（四象限 / 个体 uplift 分位数 / 合成干预日志作为主分析口径），报告写入 `outputs/consistency_report.md`。
2. 再用 Streamlit 官方 `AppTest` 跑一遍 dashboard，断言 0 异常、4 个 tab、关键子标题、滑杆随动与 GO/NO-GO 翻转。

两步都过、退出码 0 才算通过。也可单独跑：

```bash
python scripts/check_consistency.py
python -m streamlit run app/dashboard.py     # 手动打开看板
```

若 `data/processed/*.parquet` 缺失，两个验收脚本都会打印 `[PRECHECK] ...` 两行提示并以**退出码 2** 退出（区别于"检查不通过"的 1），不会抛 traceback。此时先跑 `python scripts/run_pipeline.py`。

详见 `data/data_dictionary.md` 与 `requirements/RTM.md`。

## 交付前清单（每次提交 / 投递前逐项确认）

- [ ] `python scripts/check_consistency.py` 退出码 0，且 `outputs/consistency_report.md` 结论为 PASS；重点看**废弃术语**三项是否出现有效命中（`outputs/*.md` 与 `requirements/*.md` 都在扫描范围内）。
- [ ] `python scripts/smoke_test.py` 退出码 0（看板 4 tabs + 滑杆随动 + GO/NO-GO + Tab4 清单，且已内含上一条检查）。
- [ ] `python scripts/run_pipeline.py` 能在干净 checkout 下重建全部产物（数据不入库，本机需可访问公开镜像）。
- [ ] 对外物料改过文案/图片时，重跑 `python notebooks/13_render_one_pager.py`（单页 + 数字一致）与 `python notebooks/14_render_story_deck.py`（8 项校核）。
- [ ] 合规复核：对外截图无真实公司名/订单号/手机号/精确营收；数据来源标注为公开数据集或合成；不出现企业内部数据或真实客户隐私。

## 当前状态

- [x] 仓库骨架、合规声明、数据字典
- [x] 合成数据生成器（已归档）与 UCI 数据准备 pipeline
- [x] EDA 与指标口径冻结（KPI 监控 + cohort 留存 + KPI RAG 阈值）
- [x] BRD / BPMN / 用户故事（R 线 v0.2 起）
- [x] churn + uplift 建模（含 Hillstrom 真实 A/B 复核与阴性结论）
- [x] ROI 模拟器与 Streamlit 4-tab 看板
- [x] RTM / UAT、英文 one-pager、5 页 deck
- [x] 全仓一致性检查 + 干净 clone 可运行性
