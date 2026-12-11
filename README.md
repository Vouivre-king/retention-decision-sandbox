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
- 合成时代的生成器与旧 EDA 报告已归档至 **`archive/synthetic_pipeline/`**（固定种子 20261209，纯合成，仅方法验证，**非分析结论**、不得被正式产物引用）；正式 EDA 见 `outputs/eda_report.md`。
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
archive/synthetic_pipeline/  # 合成时代归档（非分析结论，不入库引用）
data/
  raw/                 # 原始数据（不入库）
  processed/           # 清洗后数据（不入库）
notebooks/             # SQL 与 Jupyter 分析流程
requirements/          # 需求工程文档
app/                   # Streamlit 看板
outputs/               # EDA、报告、英文 memo、deck、简历表述
scripts/               # smoke test 与全仓数字一致性检查
```

## 快速开始

### 解释器（重要）

本项目的开发与验收解释器是 **Python 3.13**，本机可执行文件：

```
C:\Users\李承恭\.workbuddy\binaries\python\versions\3.13.12\python.exe
```

（目录名含 `3.13.12`，`python --version` 报告 3.13.14。）**以下命令都在这个解释器下执行。**
Windows 上请用 `python -m pip`，不要用裸 `pip`：机器上另有 PATH 上的
`D:\python\python.exe`（3.12.10），裸 pip 会把包装到另一个解释器，导致
`No module named ...` 的假缺失。本机 clone 后先确认：

```bash
python --version                       # 3.13.x
python -c "import sys; print(sys.executable)"
```

他人 clone 后可用任意 ≥3.10 的解释器，但必须全程用同一个，按 `requirements.txt` 的版本上界安装。

```bash
python -m pip install -r requirements.txt

# 1. 运行 SQL 数据准备
python notebooks/run_01_prep.py

# 2. 看板冒烟测试（含全仓数字一致性检查，见下）
python scripts/smoke_test.py

# 3. 手动打开看板
python -m streamlit run app/dashboard.py
```

`requirements.txt` 的 pandas 上界 `<3`：代码按 pandas 2.x 写，3.x 有破坏性变更；其余依赖同样加上界。

### 验收方式：跑 smoke test，不是 curl

`curl http://localhost:8512/_stcore/health` 返回 200 **只说明 Streamlit 的 HTML shell 起来了**，
看板脚本要等 websocket 连接才真正执行——curl 200 是假阳性。真正的验收是
`python scripts/smoke_test.py`：先跑 `scripts/check_consistency.py`（扫描 `outputs/*.md` + `requirements/*.md`：关键数字 vs parquet 实算，容差 0.5%；合成遗留字面值；废弃术语「四象限 / 个体 uplift 分位数 / 合成干预日志作为主分析口径」。报告 `outputs/consistency_report.md`），
再用 Streamlit 官方 `AppTest` 跑一遍 dashboard，断言 0 异常、4 个 tab、关键子标题、滑杆随动与 GO/NO-GO 翻转；两步都过、退出码 0 才算通过。
也可单独跑 `python scripts/check_consistency.py`：数字不一致、旧数字残留或废弃术语有效命中时退出码非 0；带「已移除 / 改为 / synthetic 标注」等废弃说明的历史提及不算命中，并在报告中单列。

详见 `data/data_dictionary.md` 与 `requirements/RTM.md`。

## 交付前清单（每次提交 / 投递前逐项确认）

- [ ] `python scripts/check_consistency.py` 退出码 0，且 `outputs/consistency_report.md` 结论为 PASS；重点看**废弃术语**三项是否出现有效命中（`outputs/*.md` 与 `requirements/*.md` 都在扫描范围内）。
- [ ] `python scripts/smoke_test.py` 退出码 0（看板 4 tabs + 滑杆随动 + GO/NO-GO + Tab4 清单，且已内含上一条检查）。
- [ ] 对外物料改过文案/图片时，重跑 `python notebooks/13_render_one_pager.py`（单页 + 数字一致）与 `python notebooks/14_render_story_deck.py`（8 项校核）。
- [ ] 合规复核：对外截图无真实公司名/订单号/手机号/精确营收；数据来源标注为公开数据集或合成；不出现企业内部数据或真实客户隐私。

## 当前状态

- [x] 仓库骨架、合规声明、数据字典
- [x] 合成数据生成器与 SQL 数据准备
- [x] EDA 与指标口径冻结（KPI 监控 + cohort 留存 + KPI RAG 阈值）
- [ ] BRD / BPMN / 用户故事
- [ ] churn + uplift 建模
- [ ] ROI 模拟器与 Streamlit 看板
- [ ] RTM / UAT 补齐、英文 one-pager
