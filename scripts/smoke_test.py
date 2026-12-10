"""看板冒烟测试：真正执行 dashboard.py 的 Python 逻辑。

验收方式必须是本脚本，不是 curl —— curl 200 只说明 Streamlit 的 HTML shell 起来了，
脚本要等 websocket 连接才执行，200 是假阳性。

运行：python scripts/smoke_test.py
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))


def main():
    at = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=180)
    at.run()

    assert len(at.exception) == 0, [str(e.value) for e in at.exception]

    subheaders = {s.value for s in at.subheader}
    required = {"Monthly trend", "Cohort retention heatmap", "Decile lift (OOF)"}
    missing = required - subheaders
    assert not missing, f"Missing required subheaders: {sorted(missing)}"

    print(f"PASS: 0 exceptions, {len(at.tabs)} tabs, "
          f"{len(at.subheader)} subheaders, required headings present")


if __name__ == "__main__":
    main()
