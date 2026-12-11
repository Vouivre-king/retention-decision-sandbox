"""看板冒烟测试：真正执行 dashboard.py 的 Python 逻辑。

验收方式必须是本脚本，不是 curl —— curl 200 只说明 Streamlit 的 HTML shell 起来了，
脚本要等 websocket 连接才执行，200 是假阳性。

覆盖：全仓数字一致性（check_consistency）+ 0 异常 + 三个必需子标题 +
Tab3 三个 slider 改值后输出随动 + response_cap 跨阈值时结论行 GO/NO-GO 翻转。

运行：python scripts/smoke_test.py
"""
import sys
from pathlib import Path

# Windows GBK 控制台默认编码无法输出中文与「→」，显式改 UTF-8。
# hasattr 守卫：被测试框架换成无 reconfigure 的流时不要崩。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import check_consistency
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

# 干净 clone 先挡一道：缺 parquet 时打印两行提示、退出码 2，不抛 traceback。
check_consistency.require_processed_data()


def _verdict(at):
    """从 markdown 里取判断行，返回 'go' / 'no-go' / 'other'。"""
    hits = [m.value for m in at.markdown if "VERDICT:" in m.value]
    assert hits, "VERDICT line missing from Tab3"
    text = hits[0]
    if "NO-GO" in text:
        return "no-go"
    if "→ GO" in text or "- GO" in text:
        return "go"
    return "other"


def _profit_line(at):
    hits = [m.value for m in at.markdown if "C minus B profit" in m.value]
    assert hits, "C-minus-B line missing"
    return hits[0]


def _has_nogo(at):
    return any("NO-GO: expected profit negative" in (m.value or '')
               for m in at.markdown)


def main():
    # D8-3: 全仓数字一致性先过，再看板冒烟；报告由 check_consistency 写出
    consistent, _ = check_consistency.run()
    assert consistent, "cross-repo number consistency failed; see outputs/consistency_report.md"

    at = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=180)
    at.run()
    assert len(at.exception) == 0, [str(e.value) for e in at.exception]

    subheaders = {s.value for s in at.subheader}
    required = {"Monthly trend", "Cohort retention heatmap", "Decile lift (OOF)"}
    missing = required - subheaders
    assert not missing, f"Missing required subheaders: {sorted(missing)}"

    # --- Tab3: 至少三个 slider 设置值后 at.run()，输出必须随参数变化
    profit_before = _profit_line(at)
    at.slider(key="budget").set_value(12000).run()
    assert len(at.exception) == 0, [str(e.value) for e in at.exception]
    profit_budget = _profit_line(at)
    assert profit_budget != profit_before, "Budget slider did not change output"
    at.slider(key="budget").set_value(8000).run()

    at.slider(key="margin").set_value(0.50).run()
    profit_margin = _profit_line(at)
    assert profit_margin != profit_before, "Margin slider did not change output"
    at.slider(key="margin").set_value(0.35).run()

    at.slider(key="contact").set_value(6.0).run()
    profit_contact = _profit_line(at)
    assert profit_contact != profit_before, "Contact-cost slider did not change output"
    at.slider(key="contact").set_value(2.5).run()

    # --- Tab3: cap 0.12 (GO) -> 0.02 (NO-GO) -> 0.12 (GO)
    assert _verdict(at) == "go", f"Default cap should be GO, got {_verdict(at)}"
    at.slider(key="cap").set_value(0.02).run()
    assert _verdict(at) == "no-go", f"cap=0.02 should flip to NO-GO, got {_verdict(at)}"
    at.slider(key="cap").set_value(0.12).run()
    assert _verdict(at) == "go", "cap back to 0.12 should restore GO"

    # --- Tab4: 表格行数 = 目标人数，CSV 按钮存在，cap 低时 NO-GO 横幅出现
    assert any("Illustrative list" in (m.value or '') for m in at.markdown), \
        "Tab4 disclaimer missing"
    reach = at.number_input(key="target_reach").value
    dfs = [d.value for d in at.dataframe if d.value is not None]
    rec_df = dfs[-1]
    assert len(rec_df) == reach, f"Tab4 rows {len(rec_df)} != target {reach}"
    assert any("Download CSV" in (b.label or '') for b in at.get("download_button")), \
        "CSV download button missing"
    assert not _has_nogo(at), "cap=0.12 should not show NO-GO banner"
    at.slider(key="cap").set_value(0.02).run()
    assert _has_nogo(at), "cap=0.02 should show NO-GO banner in Tab4"
    at.slider(key="cap").set_value(0.12).run()

    assert len(at.exception) == 0, [str(e.value) for e in at.exception]
    print(f"PASS: consistency OK, 0 exceptions, {len(at.tabs)} tabs, "
          f"{len(at.subheader)} subheaders, 3 sliders reactive, cap flips GO/NO-GO, "
          f"Tab4 {reach} rows + CSV + NO-GO")


if __name__ == "__main__":
    main()
