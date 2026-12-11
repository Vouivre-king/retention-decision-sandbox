# BPMN 流程圖 — as-is / to-be（留存決策沙盤）

> 狀態：Draft v0.1 · 業務場景為 B2B 禮品批發商（模擬）
> 數字全部引用 `outputs/` 已定稿文件，不自行計算；引用處標注來源。

---

## 1. as-is：現狀「拍腦袋發券」流程（泳道圖）

```mermaid
flowchart LR
    subgraph Mkt[市場/CRM]
        A[月末導出高風險名單<br/>規則：90 天無交易] --> B[統一發折扣券<br/>不區分客戶類型]
    end
    subgraph Ops[運營]
        C[次月人工對比銷售額<br/>有無發券] --> D{效果好？}
    end
    subgraph Fin[財務]
        E[按發券規模結算成本<br/>無 ROI 口徑]
    end

    B --> C
    D -->|是| F[繼續按原規模發券]
    D -->|否| G[換折扣力度再試]
    G --> C
    F --> E
    G --> E
```

**痛點（What / So What）**：
1. 無差別發券 → 本會回購的客戶也拿到折扣。`outputs/one_pager_EN.md` finding 3：在 £5,000 預算下，「對所有人發券」的期望利潤是 **−£435（95% CI −£899 ~ +£38）**——什麼都不做反而更好。
2. 不區分「救得回 / 救不回」→ 觸達成本白投。
3. 效果歸因靠人工對比，無口徑 → 回答不了「這輪 ROI 多少」。
4. 無追溯記錄，覆盤說不清發了多少券、給誰、花了多少。

## 2. to-be：目標「沙盤驅動決策」流程（泳道圖）

```mermaid
flowchart TD
    subgraph Data[數據團隊]
        A[每日快照<br/>UCI 清洗後 776,624 行 / 5,861 客戶] --> B[churn 模型打分<br/>OOF AUC 0.770 / 全新客戶 0.639]
    end
    subgraph Mkt[市場/CRM]
        C[Tab1 看風險分布<br/>主口徑 90 天流失 50.10%] --> D[Tab3 沙盤：設預算/折扣/成本]
    end
    subgraph Fin[財務 BP]
        E[Tab3 實時看 C−B 利潤差<br/>默認 £8,000 → +6,838 GBP] --> F{預算評審}
    end
    subgraph Decision[決策]
        G[Tab4 生成建議觸達名單<br/>默認 842 行 / 6 位哈希脫敏] --> H{cap 過閾值？}
        H -->|是 GO| I[按名單執行<br/>（本項目為模擬演示）]
        H -->|否 NO-GO| J[不投入，回去補信息]
    end

    B --> C
    D --> E
    F -->|通過| G
    F -->|調整| D
    I --> K[下個月用本地隨機實驗複核<br/>驗證 response_cap > 0.065]
    J --> K
    K --> A
```

**與 as-is 的關鍵差異**：
| 維度 | as-is | to-be |
|---|---|---|
| 分群 | 全量高風險統一發券 | 先打分、按風險分層；個體 uplift 排序經 Hillstrom 驗證不可識別（三目標 Qini CI 全含 0），改採「平均效果驅動」框架 |
| 預算 | 固定規模 | Tab3 六滑杆 what-if，實時看利潤差與 GO/NO-GO |
| 閾值 | 無 | 實時二分計算 breakeven cap≈0.0647（£8,000 默認參數），滑杆一動閾值就變 |
| 歸因 | 人工對比 | 假設 vs 實際用合成日誌複盤；對外結論以 `outputs/uplift_appendix.md` 為準 |

## 3. 數字引用清單（全部來自 outputs/，禁止改寫）

| 數字 | 值 | 來源文件 |
|---|---|---|
| 清洗後數據 | 776,624 行 / 5,861 客戶 | `eda_report.md` / `pipeline_summary.parquet` |
| 主口徑 90 天流失率 | 50.10%（active cohort n=2,625） | `eda_report.md` / `churn_label_audit.md` |
| churn 模型 OOF AUC | 0.770（logistic）/ 全新客戶 0.639 | `churn_model_report.md` |
| A 策略（全量發券）期望利潤 | −£435（95% CI −£899 ~ +£38） | `one_pager_EN.md` finding 3 |
| C 策略（沙盤默認 £8,000）利潤 | +6,838 GBP / 842 人 | `one_pager_EN.md` finding 4 / PROJECT_STATE 第 3 節 |
| breakeven response_cap | 0.0647（£8,000 默認參數） | `outputs/required_signal_vs_budget.png` 圖注 |
| Hillstrom 整體效應 | conversion +0.50pp、z=6.24 | `uplift_appendix.md` |
| M1 平均留存 | 21.0% | `eda_report.md` |

## 4. 變更記錄

| 日期 | 版本 | 變更 |
|---|---|---|
| 2026-12-11 | v0.1 | 初版：as-is / to-be 泳道圖、痛點對比、數字引用清單（全部源自 outputs/ 定稿） |
