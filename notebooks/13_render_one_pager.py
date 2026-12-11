"""D8-1: render the recruiter one-pager (figure + self-contained HTML).

Source of truth for wording is outputs/one_pager_EN.md — this script never
rewrites it. It:
  A. draws outputs/figures/required_signal_vs_budget.png from simulator.breakeven_cap
  B. renders outputs/one_pager_EN.html (A4, self-contained, base64 image)
  C. writes outputs/one_pager_PDF_notes.md (browser -> PDF; weasyprint absent)
  D. verifies: md body == HTML body (tag-stripped diff), figure annotations
     == breakeven_cap() returns, and single-page fit via headless Chromium.

Run: python notebooks/13_render_one_pager.py
"""
import base64
import html as html_mod
import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import simulator  # noqa: E402

MD = ROOT / "outputs" / "one_pager_EN.md"
HTML_OUT = ROOT / "outputs" / "one_pager_EN.html"
PDF_NOTES = ROOT / "outputs" / "one_pager_PDF_notes.md"
CHECK_REPORT = ROOT / "outputs" / "one_pager_render_check.md"
FIG = ROOT / "outputs" / "figures" / "required_signal_vs_budget.png"
CAPTION = ("Required response quality rises with budget: "
           "£2k→0.034, £8k→0.065, £20k→0.105.")
ANNOT_BUDGETS = (2000, 8000, 20000)

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


# ---------------------------------------------------------------- A. figure
def render_figure():
    params = simulator.default_params()
    budgets = list(range(2000, 20001, 1000))
    caps = [simulator.breakeven_cap(b, params) for b in budgets]
    assert all(c is not None for c in caps), "breakeven_cap returned None in sweep"

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(budgets, caps, color="#54A24B", lw=2, marker="o", ms=4,
            label="minimum response_cap to break even")
    ax.fill_between(budgets, 0, caps, color="#54A24B", alpha=0.06)

    for b in ANNOT_BUDGETS:
        cap = simulator.breakeven_cap(b, params)
        ax.scatter([b], [cap], color="#C0392B", zorder=5)
        # first point sits on the left axis — nudge its label right so it reads
        dx = 8 if b == min(ANNOT_BUDGETS) else 0
        ha = "left" if b == min(ANNOT_BUDGETS) else "center"
        ax.annotate(f"£{b//1000}k → {cap:.3f}", (b, cap),
                    textcoords="offset points", xytext=(dx, 12),
                    ha=ha, fontsize=10, color="#C0392B")

    ax.set_xlim(2000, 20000)
    ax.set_ylim(0, max(caps) * 1.18)
    ax.set_xlabel("Budget (GBP)")
    ax.set_ylabel("Required response_cap (break-even)")
    ax.set_title("Required response quality rises with budget")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=10)
    fig.text(0.5, 0.005, "Uplift-first targeting breaks even only above this line",
             ha="center", fontsize=10, color="#555555")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(FIG, dpi=150)
    plt.close(fig)
    return dict(zip(budgets, caps))


# ---------------------------------------------------------------- B. HTML
def inline(text):
    """Escape then convert **bold** / *em* — wording untouched."""
    out = html_mod.escape(text)
    out = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", out)
    out = re.sub(r"\*(.+?)\*", r"<em>\1</em>", out)
    return out


def body_blocks(md_text):
    """Split the md into (kind, text) blocks; skip comments/hr/figure marker."""
    md_text = re.sub(r"<!--.*?-->", "", md_text, flags=re.S)
    blocks = []
    for raw in md_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line == "---":
            blocks.append(("hr", ""))
        elif line.startswith("### "):
            blocks.append(("h3", line[4:]))
        elif line.startswith("# "):
            blocks.append(("h1", line[2:]))
        elif re.match(r"^\d+\.\s", line):
            blocks.append(("oli", re.sub(r"^\d+\.\s", "", line)))
        elif line.startswith("- "):
            blocks.append(("uli", line[2:]))
        else:
            blocks.append(("p", line))
    return blocks


def group_lists(blocks):
    """Merge consecutive uli/oli into one list block."""
    out, i = [], 0
    while i < len(blocks):
        kind, _ = blocks[i]
        if kind in ("uli", "oli"):
            items = []
            while i < len(blocks) and blocks[i][0] == kind:
                items.append(blocks[i][1])
                i += 1
            out.append((kind + "_list", items))
        else:
            out.append(blocks[i])
            i += 1
    return out


def render_html(md_text):
    blocks = group_lists(body_blocks(md_text))
    b64 = base64.b64encode(FIG.read_bytes()).decode("ascii")
    parts = []
    figure_html = (
        '<figure>\n'
        f'  <img src="data:image/png;base64,{b64}" '
        'alt="Break-even response_cap rises from 0.034 at GBP 2k to 0.105 at GBP 20k">\n'
        f'  <figcaption>{html_mod.escape(CAPTION)}</figcaption>\n'
        '</figure>\n'
    )
    inserted = False
    for kind, val in blocks:
        if kind == "h1":
            parts.append(f'<h1>{inline(val)}</h1>')
        elif kind == "h3":
            parts.append(f'<h3 class="deck">{inline(val)}</h3>')
        elif kind == "p":
            # Figure goes after "Four findings." list, before "The recommendation".
            if val.startswith("**The recommendation.**") and not inserted:
                parts.append(figure_html)
                inserted = True
            parts.append(f'<p>{inline(val)}</p>')
        elif kind == "uli_list":
            parts.append('<ul>\n' + "\n".join(f'  <li>{inline(x)}</li>' for x in val) + '\n</ul>')
        elif kind == "oli_list":
            parts.append('<ol>\n' + "\n".join(f'  <li>{inline(x)}</li>' for x in val) + '\n</ol>')
        elif kind == "hr":
            parts.append('<hr>')
    assert inserted, "figure insertion point not found"
    body = "\n".join(parts)

    css = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
@page { size: A4; margin: 18mm; }
html, body { background: #ffffff; color: #1a1a1a; margin: 0; padding: 0; }
body {
  font-family: Georgia, 'Times New Roman', serif;
  font-size: 10.5pt; line-height: 1.5; max-width: 174mm; margin: 0 auto;
}
h1 { font-size: 12pt; font-weight: 600; letter-spacing: .02em;
     color: #4C78A8; margin: 0 0 0.4mm 0; }
h3.deck { font-size: 14pt; font-weight: 700; line-height: 1.3;
          color: #1f3864; margin: 0 0 1mm 0; }
p { margin: 0 0 0.4mm 0; text-align: justify; }
strong { font-weight: 700; }
ul, ol { margin: 0 0 0.4mm 0; padding-left: 6mm; }
li { margin: 0 0 0.15mm 0; }
hr { border: 0; border-top: 1px solid #cccccc; margin: 0.6mm 0; }
figure { margin: 0.6mm 0 0.6mm 0; text-align: center; }
figure img { width: 100%; max-height: 42mm; object-fit: contain; }
figcaption { font-size: 9.2pt; color: #555555; margin-top: 0.6mm; }
@media print {
  body { max-width: none; }
  h3.deck { break-after: avoid; }
  figure { break-inside: avoid; }
}
"""
    return ("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<title>Retention Decision Sandbox — one-pager</title>\n"
            f"<style>{css}</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n")


def write_pdf_notes():
    PDF_NOTES.write_text(
        "# Generating the PDF\n\n"
        "WeasyPrint is not installed in this environment, and no heavy PDF "
        "dependency is added for this project. To get the PDF:\n\n"
        "1. Open `outputs/one_pager_EN.html` in a browser (Chrome / Edge / Firefox).\n"
        "2. Press **Ctrl+P** (Cmd+P on macOS).\n"
        "3. Destination: **Save as PDF**; paper **A4**; margins **Default**.\n"
        "4. Turn **Headers and footers OFF**.\n"
        "5. Save as `one_pager_EN.pdf`.\n\n"
        "The HTML is self-contained (the chart is embedded as base64), so it "
        "prints identically offline. `@media print` sets A4, 18mm margins and "
        "hides screen-only elements. If this build environment has a headless "
        "Chromium/Edge available, `notebooks/13_render_one_pager.py` uses it "
        "only to verify one-page fit — no dependency is installed.\n",
        encoding="utf-8")


# ---------------------------------------------------------------- D. checks
def check_text_diff(md_text, html_text):
    def plain_md(t):
        t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
        t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
        t = re.sub(r"\*(.+?)\*", r"\1", t)
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        lines = [re.sub(r"^(#{1,3}\s|-\s|\d+\.\s)", "", ln) for ln in lines]
        lines = [ln for ln in lines if ln != "---"]
        return [html_mod.unescape(x) for x in lines]

    def plain_html(t):
        # Strip head/style/title (UI chrome, not body) and figcaption (the
        # caption is a figure label from the md comment, not prose).
        t = re.sub(r"<head.*?</head>", "", t, flags=re.S)
        t = re.sub(r"<style.*?</style>", "", t, flags=re.S)
        t = re.sub(r"<figcaption.*?</figcaption>", "", t, flags=re.S)
        t = re.sub(r"<[^>]+>", "", t)
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        return [html_mod.unescape(x) for x in lines]

    # md body has no figcaption line; the caption comes from the md comment.
    md_lines, html_lines = plain_md(md_text), plain_html(html_text)
    return md_lines, html_lines, md_lines == html_lines


def check_annotations(capmap):
    p = simulator.default_params()
    rows = []
    for b in ANNOT_BUDGETS:
        actual = simulator.breakeven_cap(b, p)
        rows.append((b, actual, f"{actual:.3f}"))
    expected = {2000: "0.034", 8000: "0.065", 20000: "0.105"}
    ok = all(label == expected[b] for b, _, label in rows)
    return rows, ok


def check_caption(md_text, html_text):
    """Caption in HTML figcaption must equal the one written in the md comment."""
    m = re.search(r'Caption:\s*"(.+?)"', md_text, flags=re.S)
    md_cap = m.group(1).strip() if m else None
    h = re.search(r"<figcaption>(.*?)</figcaption>", html_text, flags=re.S)
    html_cap = html_mod.unescape(h.group(1)).strip() if h else None
    return md_cap, html_cap, (md_cap == html_cap == CAPTION)


def check_single_page(html_path):
    """Use an installed headless Chromium/Edge to count PDF pages. No install."""
    import shutil
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("msedge"), shutil.which("chrome"),
    ]
    exe = next((c for c in candidates if c and Path(c).exists()), None)
    if not exe:
        return None, "no headless browser available"
    tmp = ROOT / "outputs" / "_one_pager_check.pdf"
    # Use a fresh OS temp profile so no project files are created/removed here
    # (the project's safe-delete guard blocks bulk removal inside outputs/).
    import tempfile
    udd = Path(tempfile.mkdtemp(prefix="onepager_edge_"))
    cmd = [exe, "--headless", "--disable-gpu", f"--user-data-dir={udd}",
           "--no-pdf-header-footer", f"--print-to-pdf={tmp}",
           html_path.resolve().as_uri()]
    try:
        subprocess.run(cmd, capture_output=True, timeout=90)
    except Exception as exc:  # noqa: BLE001
        return None, f"headless run failed: {exc}"
    if not tmp.exists():
        return None, "headless run produced no PDF"
    data = tmp.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page\b", data))
    tmp.unlink(missing_ok=True)
    return pages, exe


def main():
    md_text = MD.read_text(encoding="utf-8")
    capmap = render_figure()
    html_text = render_html(md_text)
    HTML_OUT.write_text(html_text, encoding="utf-8")
    write_pdf_notes()

    md_lines, html_lines, text_ok = check_text_diff(md_text, html_text)
    ann_rows, ann_ok = check_annotations(capmap)
    md_cap, html_cap, cap_ok = check_caption(md_text, html_text)
    pages, browser = check_single_page(HTML_OUT)

    report = [
        "# One-pager render check (D8-1)", "",
        f"- MD body lines: {len(md_lines)}; HTML body lines: {len(html_lines)}; "
        f"tag-stripped diff: **{'PASS' if text_ok else 'FAIL'}**",
        f"- Figure annotations vs breakeven_cap(): **{'PASS' if ann_ok else 'FAIL'}**",
        f"- Figure caption (md comment == HTML figcaption): **{'PASS' if cap_ok else 'FAIL'}**",
        f"  - md: {md_cap!r}", f"  - html: {html_cap!r}",
    ]
    for b, actual, label in ann_rows:
        report.append(f"  - £{b//1000}k: computed {actual:.6f} → label {label}")
    if pages is not None:
        report.append(f"- Single-page fit: **{'PASS' if pages == 1 else 'FAIL'}** "
                      f"({pages} page(s), via {Path(browser).name})")
    else:
        report.append(f"- Single-page fit: **UNVERIFIED** ({browser})")
    report += ["", "## Tag-stripped paragraph diff", ""]
    if not text_ok:
        import difflib
        report += [f"  {ln}" for ln in difflib.unified_diff(
            md_lines, html_lines, fromfile="md", tofile="html", lineterm="")]
    else:
        report.append("  No differences — every md paragraph appears verbatim in HTML.")
    CHECK_REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\n".join(report))
    print(f"\nWrote: {FIG.name}, {HTML_OUT.name}, {PDF_NOTES.name}")
    if not (text_ok and ann_ok and cap_ok):
        raise SystemExit(2)
    if pages not in (None, 1):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
