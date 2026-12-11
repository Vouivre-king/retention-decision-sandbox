"""从零重建全部分析产物（干净 clone 用）。

前置：python -m pip install -r requirements.txt
运行：python scripts/run_pipeline.py

行为：
- `--dry-run`：只打印 8 步计划的「输入 → 输出 → 预计耗时」，不下载、不执行，退出码 0。
- 先取两份公开原始数据（UCI Online Retail II 镜像、Hillstrom 真实 A/B），
  已存在且校验通过则跳过；下载失败给友好提示、退出码 2，不抛堆栈。
- 按固定顺序跑 8 步，任一失败即停（退出码 1）。
- 每步打印「输入 → 输出 → 行数」，最后一步是 smoke test（内含一致性检查）。
- 原始数据与 parquet 均被 .gitignore 排除，不会入库。

运行目录固定为仓库根；用同一个解释器（sys.executable）执行所有子进程。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

# Windows GBK 控制台默认编码无法输出中文与「→」，显式改 UTF-8。
# hasattr 守卫：被测试框架换成无 reconfigure 的流时不要崩。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

UCI_RDA = RAW / "onlineretail2.rda"
UCI_URL = "https://cdn.jsdelivr.net/gh/allanvc/onlineretail2@master/data/onlineretail2.rda"
HILL_CSV = RAW / "hillstrom_email_marketing.csv"
HILL_URLS = (
    "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
    "https://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
)
HILL_SHA = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"

# (标题, 输入(相对路径), 输出(相对路径), 命令列表(相对路径), 预计耗时(粗估))
# 耗时是普通笔记本上的量级参考，仅用于 dry-run 展示；实际取决于机器与是否已有缓存。
STEPS = [
    ("1/8  UCI 原始表 → 规范 parquet", "data/raw/onlineretail2.rda",
     "data/raw/online_retail_ii.parquet", ["notebooks/load_uci.py"], "约 10–30 秒"),
    ("2/8  清洗与对账", "data/raw/online_retail_ii.parquet",
     "data/processed/uci_clean.parquet + uci_cancelled.parquet", ["notebooks/03_clean_uci.py"],
     "约 20–60 秒"),
    ("3/8  双 cohort 标签审计", "data/processed/uci_clean.parquet",
     "data/processed/churn_labels_active.parquet + churn_labels_full.parquet",
     ["notebooks/04_churn_label_audit.py"], "约 5–20 秒"),
    ("4/8  churn 建模与外推拆分", "data/processed/churn_labels_active.parquet",
     "data/processed/churn_scores.parquet + churn_model_report.md §7",
     ["notebooks/05_churn_model.py", "notebooks/06_external_overlap_check.py",
      "notebooks/06_prior_correction.py"], "约 2–5 分钟"),
    ("5/8  ROI + uplift 诊断", "data/processed/churn_scores.parquet",
     "data/processed/roi_budget_curve.parquet + uplift_report.md",
     ["notebooks/06_roi_simulator.py", "notebooks/07_uplift_hillstrom.py",
      "notebooks/08_uplift_diagnostics.py", "notebooks/09_uplift_v2_multitarget.py"],
     "约 3–10 分钟"),
    ("6/8  Hillstrom 锚定 response_cap", "data/raw/hillstrom_email_marketing.csv",
     "data/processed/hillstrom_overall_effect.parquet + response_cap_scan.parquet",
     ["notebooks/10_response_cap_anchor.py"], "约 10–30 秒"),
    ("7/8  看板输入导出", "data/processed/churn_model_report.md + churn_scores.parquet",
     "data/processed/feature_importance.parquet + pipeline_summary.parquet + auc_summary.parquet",
     ["notebooks/11_export_dashboard_inputs.py"], "约 5–20 秒"),
    ("8/8  验收（一致性 + 看板冒烟）", "data/processed/*.parquet",
     "outputs/consistency_report.md + smoke test PASS", ["scripts/smoke_test.py"],
     "约 1–3 分钟"),
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fetch(url: str, dest: Path) -> None:
    """流式下载；失败清理半成品，由调用方换下一个候选地址。"""
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _download_raw() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)

    if UCI_RDA.exists() and UCI_RDA.stat().st_size > 1_000_000:
        print(f"[data] reuse {UCI_RDA.relative_to(ROOT)}")
    else:
        print(f"[data] downloading UCI mirror → {UCI_RDA.relative_to(ROOT)}")
        try:
            _fetch(UCI_URL, UCI_RDA)
        except Exception as exc:
            print(f"[DATA] UCI download failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            print(f"[DATA] Put onlineretail2.rda in data/raw/ manually from {UCI_URL}", file=sys.stderr)
            raise SystemExit(2)

    if HILL_CSV.exists() and _sha256(HILL_CSV) == HILL_SHA:
        print(f"[data] reuse {HILL_CSV.relative_to(ROOT)} (SHA256 verified)")
        return

    for url in HILL_URLS:
        print(f"[data] downloading Hillstrom A/B → {HILL_CSV.relative_to(ROOT)}")
        try:
            _fetch(url, HILL_CSV)
            if _sha256(HILL_CSV) == HILL_SHA:
                print("[data] SHA256 verified")
                return
            print(f"[data] SHA256 mismatch from {url}, trying next source", file=sys.stderr)
            HILL_CSV.unlink(missing_ok=True)
        except Exception as exc:
            print(f"[data] download failed ({type(exc).__name__}) from {url}", file=sys.stderr)
    print("[DATA] Hillstrom CSV not available from configured sources.", file=sys.stderr)
    print(f"[DATA] Download it manually to {HILL_CSV.relative_to(ROOT)}", file=sys.stderr)
    print(f"[DATA] Expected SHA256: {HILL_SHA}", file=sys.stderr)
    raise SystemExit(2)


def _row_counts(paths: list[Path]) -> str:
    """只统计存在的 parquet；报告/图片等产物只列文件名。"""
    if not paths:
        return "—"
    bits = []
    for p in paths:
        if not p.exists():
            continue
        if p.suffix == ".parquet":
            import pyarrow.parquet as pq

            bits.append(f"{p.name}={pq.ParquetFile(p).metadata.num_rows}")
        else:
            bits.append(p.name)
    return ", ".join(bits) if bits else "—"


def print_plan() -> None:
    """只打印计划：不下载原始数据、不执行任何脚本。"""
    print("DRY RUN — 只打印计划，不下载原始数据、不执行任何脚本。")
    print("[data] 实跑时先校验并按需下载两份公开数据（UCI 镜像 / Hillstrom A/B），本轮跳过。\n")
    for title, inp, out, commands, est in STEPS:
        print(f"[{title}]")
        print(f"  input:  {inp}")
        print(f"  output: {out}")
        print(f"  预计耗时: {est}（粗估；{len(commands)} 个脚本）")
    print("\n实际执行：python scripts/run_pipeline.py")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从零重建全部分析产物（干净 clone 用）")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印 8 步计划的输入→输出→预计耗时，不下载、不执行")
    args = parser.parse_args(argv)

    if args.dry_run:
        print_plan()
        return 0

    os.chdir(ROOT)
    _download_raw()

    for title, inp, out, commands, est in STEPS:
        print(f"\n[{title}]")
        print(f"  input:  {inp}")
        print(f"  output: {out}")
        out_paths = [ROOT / part.strip() for part in out.replace(" + ", " + ").split(" + ")
                     if part.strip()]
        for rel in commands:
            result = subprocess.run([sys.executable, rel], cwd=ROOT)
            if result.returncode != 0:
                print(f"[PIPELINE FAILED] {rel} exited with {result.returncode}", file=sys.stderr)
                print("Fix the failing step, then rerun: python scripts/run_pipeline.py", file=sys.stderr)
                return 1
        print(f"  rows:  {_row_counts(out_paths)}")

    print("\nPIPELINE PASS: all 8 steps rebuilt; smoke test exited 0.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
