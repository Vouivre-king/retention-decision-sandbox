"""D8-2: render the 5-slide interview story deck (16:9 HTML + PDF).

Source of truth for wording/numbers is outputs/one_pager_EN.md. This script
never edits it. It:
  - builds a REAL-UCI calendar-effect heatmap (the old cohort_heatmap.png is
    synthetic-data based and must not appear in a recruiter artifact);
  - renders a self-contained 16:9 HTML (base64 images, no external CSS/JS);
  - exports the PDF with an already-installed headless Edge (no new dependency);
  - verifies: exactly 5 slides/pages, 16:9 MediaBox, font floor, word cap,
    every number present in the one-pager, theme colors only, stair chart
    byte-identical to the approved figure.

Run: python notebooks/14_render_story_deck.py
"""
import base64
import html as html_mod
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "outputs" / "one_pager_EN.md"
HTML_OUT = ROOT / "outputs" / "story_deck_5slides.html"
PDF_OUT = ROOT / "outputs" / "story_deck_5slides.pdf"
CHECK_REPORT = ROOT / "outputs" / "story_deck_check.md"
FIG_CAL = ROOT / "outputs" / "figures" / "cohort_calendar_effect.png"
FIG_LIFT = ROOT / "outputs" / "figures" / "lift_chart.png"
FIG_STAIR = ROOT / "outputs" / "figures" / "required_signal_vs_budget.png"

# Palette: every hex already used in outputs/one_pager_EN.html, app/theme.py or
# the repo figures. No new color is introduced.
ALLOWED_COLORS = {
    "ffffff", "1a1a1a", "4c78a8", "1f3864", "555555", "cccccc",
    "e2e8f0", "f58518", "54a24b", "c0392b", "94a3b8", "64748b",
    "475569", "5a6b7b", "7a8896", "1e3a5f", "2e6f9e", "d98b3a", "b45309",
}

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


# ------------------------------------------------------- real-data heatmap
def render_calendar_heatmap():
    """90-day full-cohort churn at two cutoffs, computed from real UCI data.

    Replicates the audit() definition in 04_churn_label_audit.py:
    full cohort = >=1 valid transaction in [cutoff-12m, cutoff);
    churn = 0 valid transactions in [cutoff, cutoff+90d).
    Only the two numbers already in the one-pager are annotated.
    """
    df = pd.read_parquet(ROOT / "data" / "processed" / "uci_clean.parquet")
    df["invoice_ts"] = pd.to_datetime(df["invoice_ts"])
    rates, sizes = [], []
    for cutoff_s in ("2011-06-09", "2011-09-09"):
        cutoff = pd.Timestamp(cutoff_s)
        feat = df[(df["invoice_ts"] >= cutoff - pd.DateOffset(months=12))
                  & (df["invoice_ts"] < cutoff)]
        orders = feat.groupby("customer_id")["invoice_no"].nunique()
        lab = df[(df["invoice_ts"] >= cutoff)
                 & (df["invoice_ts"] < cutoff + pd.Timedelta(days=90))]
        active = set(lab["customer_id"].unique())
        churn = (~orders.index.isin(active)).astype(int)
        rates.append(float(churn.mean()) * 100)
        sizes.append(int(len(orders)))
    # Hard assertions: real data must reproduce the one-pager numbers.
    assert abs(rates[0] - 63.93) < 0.01 and abs(rates[1] - 49.50) < 0.01, rates
    labels = [f"{r:.1f}%" for r in rates]  # 63.9% / 49.5% — both in the md
    assert labels == ["63.9%", "49.5%"], labels

    mat = np.array(rates).reshape(2, 1)
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks([0], ["90-day churn"])
    ax.set_yticks([0, 1], ["June cutoff", "September cutoff"])
    for i, lab in enumerate(labels):
        ax.text(0, i, lab, ha="center", va="center", fontsize=20, fontweight="bold",
                color="white" if rates[i] > 55 else "#1f3864")
    ax.set_title("Same customer rule, different calendar window")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="churn %")
    fig.tight_layout()
    fig.savefig(FIG_CAL, dpi=150)
    plt.close(fig)
    return list(zip(["June", "September"], labels, sizes, rates))


# ------------------------------------------------------------------- HTML
def b64(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


CSS = """
@page { size: 13.333in 7.5in; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: #ffffff; color: #1a1a1a; }
body { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; }
.slide {
  width: 13.333in; height: 7.5in; padding: 0.62in 0.78in;
  page-break-after: always; position: relative; overflow: hidden;
  background: #ffffff; border-bottom: 1px solid #e2e8f0;
}
.slide:last-child { page-break-after: auto; border-bottom: 0; }
.slide-title { font-size: 40pt; line-height: 1.1; color: #1f3864; margin: 0 0 0.18in; font-weight: 700; }
.slide-sub { font-size: 22pt; color: #4c78a8; margin: 0 0 0.30in; }
.slide-foot { position: absolute; left: 0.78in; bottom: 0.34in; font-size: 14pt; color: #555555; }
.strategy-row { display: flex; gap: 0.28in; margin-top: 0.30in; }
.strategy {
  flex: 1; min-height: 1.30in; border: 2px solid #4c78a8; border-radius: 0.12in;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  gap: 0.10in; background: #ffffff;
}
.strategy:nth-child(2) { border-color: #f58518; }
.strategy:nth-child(3) { border-color: #54a24b; }
.strategy-label { font-size: 15pt; color: #1f3864; }
.find-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.24in 0.50in; }
.find { border-left: 5px solid #4c78a8; padding-left: 0.18in; }
.find:nth-child(2) { border-color: #54a24b; }
.find:nth-child(3) { border-color: #f58518; }
.find:nth-child(4) { border-color: #1f3864; }
.find-title { font-size: 19pt; color: #1f3864; }
.find-num { font-size: 28pt; font-weight: 700; color: #4c78a8; }
.side-by-side { display: flex; gap: 0.50in; align-items: stretch; }
.cmp { flex: 1; border: 2px solid #4c78a8; border-radius: 0.12in; padding: 0.24in; text-align: center; }
.cmp.unseen { border-color: #f58518; }
.cmp-label { font-size: 20pt; color: #1f3864; }
.cmp-num { font-size: 40pt; font-weight: 700; color: #4c78a8; }
.cmp.unseen .cmp-num { color: #f58518; }
.sentence { font-size: 18pt; color: #555555; margin-top: 0.24in; }
.chart { text-align: center; }
.chart img { max-height: 4.55in; max-width: 100%; object-fit: contain; }
.chart.small img { max-height: 2.05in; }
.chart.small { text-align: center; margin-top: 0.12in; }
.caption { font-size: 14pt; color: #555555; margin-top: 0.08in; }
.conclusion-box {
  margin-top: 0.16in; border: 3px solid #54a24b; border-radius: 0.10in;
  padding: 0.16in 0.24in; font-size: 20pt; color: #1f3864; font-weight: 700;
  text-align: center;
}
.stat-row { display: flex; gap: 0.34in; margin: 0.12in 0 0.30in; }
.stat {
  flex: 1; border-top: 5px solid #4c78a8; padding-top: 0.16in; text-align: center;
  font-size: 26pt; font-weight: 700; color: #1f3864;
}
.stat:nth-child(2) { border-color: #f58518; }
.stat:nth-child(3) { border-color: #54a24b; }
.stat-note { font-size: 14pt; font-weight: 400; color: #555555; display: block; margin-top: 0.06in; }
.statement { font-size: 18pt; color: #1a1a1a; margin: 0.10in 0; }
.last-line { font-size: 16pt; color: #555555; margin-top: 0.34in; border-top: 1px solid #cccccc; padding-top: 0.16in; }
@media print { .slide { page-break-inside: avoid; } }
"""


def build_html():
    cal, lift, stair = b64(FIG_CAL), b64(FIG_LIFT), b64(FIG_STAIR)
    slides = [
        # 1 — the question (minimal diagram: three strategies, no data)
        f"""<section class="slide">
  <h1 class="slide-title">The £8,000 question</h1>
  <p class="slide-sub">Who should get a retention offer — and how much is it worth?</p>
  <div class="strategy-row">
    <div class="strategy"><div class="strategy-label">Contact all</div></div>
    <div class="strategy"><div class="strategy-label">High-risk only</div></div>
    <div class="strategy"><div class="strategy-label">Uplift-first</div></div>
  </div>
  <div class="slide-foot">UCI Online Retail II · 1.07M transactions · 5,861 B2B customers</div>
</section>""",
        # 2 — four findings, conclusion only, real-data calendar heatmap
        f"""<section class="slide">
  <h1 class="slide-title">What the data said</h1>
  <div class="find-grid">
    <div class="find"><div class="find-title">Churn follows the calendar</div><div class="find-num">63.9% / 49.5%</div></div>
    <div class="find"><div class="find-title">Ranking beats recency</div><div class="find-num">+0.118</div></div>
    <div class="find"><div class="find-title">Contacting everyone destroys value</div><div class="find-num">−£435</div></div>
    <div class="find"><div class="find-title">One parameter decides</div><div class="find-num">0.065</div></div>
  </div>
  <div class="chart small">
    <img src="data:image/png;base64,{cal}" alt="Real UCI 90-day churn by cutoff window">
    <div class="caption">90-day full-cohort churn, two cutoff windows</div>
  </div>
</section>""",
        # 3 — where the model works / doesn't
        f"""<section class="slide">
  <h1 class="slide-title">Where the model works — and where it doesn't</h1>
  <div class="side-by-side">
    <div class="cmp"><div class="cmp-label">Returning customers</div><div class="cmp-num">0.77</div></div>
    <div class="cmp unseen"><div class="cmp-label">Unseen customers</div><div class="cmp-num">0.64</div></div>
  </div>
  <p class="sentence">Every customer is unseen at scoring time. Plan for 0.64.</p>
  <div class="chart small">
    <img src="data:image/png;base64,{lift}" alt="Real UCI top-decile lift chart">
    <div class="caption">Ranking is not just recency</div>
  </div>
</section>""",
        # 4 — decision rule (approved stair chart, unchanged)
        f"""<section class="slide">
  <h1 class="slide-title">The decision rule</h1>
  <div class="chart">
    <img src="data:image/png;base64,{stair}" alt="Required response cap rises with budget">
    <div class="caption">£2k → 0.034 · £8k → 0.065 · £20k → 0.105</div>
  </div>
  <div class="conclusion-box">Pilot £5k–8k. Scale only above the line.</div>
</section>""",
        # 5 — what could not be proved
        """<section class="slide">
  <h1 class="slide-title">What I could not prove</h1>
  <div class="stat-row">
    <div class="stat">+0.50pp<span class="stat-note">z = 6.24</span></div>
    <div class="stat">Qini CI includes zero<span class="stat-note">three outcomes</span></div>
    <div class="stat">ρ = −0.15<span class="stat-note">external direction</span></div>
  </div>
  <p class="statement">I report the negative result rather than p-hack it.</p>
  <div class="last-line">What transfers is the test sequence, not the verdict.</div>
</section>""",
    ]
    body = "\n".join(slides)
    return ("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<title>Retention Decision Sandbox — story deck</title>\n"
            f"<style>{CSS}</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n")


# ------------------------------------------------------------------ checks
NUM_RE = re.compile(r"(?:−|-)?\s*(?:£)?\s*(\d[\d,]*(?:\.\d+)?)\s*(M|k|%|pp)?")


def canon_num(match):
    val = float(match.group(1).replace(",", ""))
    unit = match.group(2) or ""
    if unit == "M":
        val *= 1_000_000
    elif unit == "k":
        val *= 1_000
    # Leading sign matters for −£435 / −0.15; capture it separately.
    raw = match.group(0)
    if raw.lstrip().startswith(("−", "-")):
        val = -val
    return round(val, 6)


def numbers_in(text):
    return {canon_num(m) for m in NUM_RE.finditer(text)}


def slide_texts(html_text):
    out = []
    for m in re.finditer(r"<section class=\"slide\">(.*?)</section>", html_text, re.S):
        seg = m.group(1)
        seg = re.sub(r"<[^>]+>", " ", seg)
        out.append(html_mod.unescape(seg))
    return out


def check_numbers(md_text, html_text):
    md_nums = numbers_in(md_text)
    slides = slide_texts(html_text)
    per_slide = [numbers_in(s) for s in slides]
    extra = {i + 1: sorted(s - md_nums) for i, s in enumerate(per_slide) if s - md_nums}
    return md_nums, per_slide, extra


def check_words(html_text):
    slides = slide_texts(html_text)
    counts = []
    for s in slides:
        seg = re.sub(r"<[^>]+>", " ", s)
        counts.append(len(re.findall(r"[A-Za-z][A-Za-z'’\-]*", seg)))
    return counts


def check_fonts(html_text):
    sizes = [float(x) for x in re.findall(r"font-size:\s*([\d.]+)pt", html_text)]
    return min(sizes), max(sizes), sizes


def check_colors(html_text):
    used = {c.lower() for c in re.findall(r"#([0-9a-fA-F]{6})", html_text)}
    return used, used - ALLOWED_COLORS


def check_stair_bytes(html_text):
    m = re.search(r'data:image/png;base64,([A-Za-z0-9+/=]+)" alt="Required response', html_text)
    if not m:
        return False
    return base64.b64decode(m.group(1)) == FIG_STAIR.read_bytes()


def print_pdf(html_path):
    exe_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("msedge"), shutil.which("chrome"),
    ]
    exe = next((c for c in exe_candidates if c and Path(c).exists()), None)
    if not exe:
        return None, None, "no headless browser"
    udd = Path(tempfile.mkdtemp(prefix="deck_edge_"))
    cmd = [exe, "--headless", "--disable-gpu", f"--user-data-dir={udd}",
           "--no-pdf-header-footer", f"--print-to-pdf={PDF_OUT}",
           html_path.resolve().as_uri()]
    subprocess.run(cmd, capture_output=True, timeout=120)
    if not PDF_OUT.exists():
        return None, None, "headless run produced no PDF"
    data = PDF_OUT.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page\b", data))
    box = re.search(rb"/MediaBox\s*\[([^\]]+)\]", data)
    m = re.search(rb"([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", box.group(1)) if box else None
    ratio = float(m.group(3)) / float(m.group(4)) if m else None
    return pages, ratio, Path(exe).name


def main():
    md_text = MD.read_text(encoding="utf-8")
    cal_rows = render_calendar_heatmap()
    html_text = build_html()
    HTML_OUT.write_text(html_text, encoding="utf-8")
    pages, ratio, browser = print_pdf(HTML_OUT)

    slide_count = len(re.findall(r'<section class="slide">', html_text))
    md_nums, per_slide, extra = check_numbers(md_text, html_text)
    word_counts = check_words(html_text)
    font_min, font_max, _ = check_fonts(html_text)
    used_colors, bad_colors = check_colors(html_text)
    stair_ok = check_stair_bytes(html_text)

    report = [
        "# Story deck render check (D8-2)", "",
        f"- Slides in HTML: **{slide_count}** (expect 5) — "
        f"{'PASS' if slide_count == 5 else 'FAIL'}",
        f"- PDF pages: **{pages}** (expect 5) — {'PASS' if pages == 5 else 'FAIL'} via {browser}",
        f"- PDF MediaBox aspect: **{ratio:.4f}** (16:9 = 1.7778) — "
        f"{'PASS' if ratio and abs(ratio - 16/9) < 0.01 else 'FAIL'}",
        f"- Font floor: min **{font_min}pt** / max {font_max}pt (body >= 14pt) — "
        f"{'PASS' if font_min >= 14 else 'FAIL'}",
        f"- Word cap per slide (1,2,3,5 <= 40): {word_counts} — "
        f"{'PASS' if all(word_counts[i] <= 40 for i in (0,1,2,4)) else 'FAIL'}",
        f"- Numbers: every deck number present in one_pager_EN.md — "
        f"{'PASS' if not extra else 'FAIL'}",
        f"- Colors: {len(used_colors)} hex codes, all in existing theme — "
        f"{'PASS' if not bad_colors else 'FAIL'}; unexpected={sorted(bad_colors)}",
        f"- Stair chart byte-identical to approved figure — "
        f"{'PASS' if stair_ok else 'FAIL'}",
        "", "## Real-data calendar figure (replaces synthetic cohort_heatmap.png)", "",
    ]
    for name, label, n, rate in cal_rows:
        report.append(f"  - {name} cutoff: n={n:,}, 90-day churn {rate:.2f}% → shown {label}")
    report += ["", "## Number sets per slide", ""]
    for i, nums in enumerate(per_slide):
        report.append(f"  - slide {i+1}: {sorted(nums)}")
    report += ["", "## Excess numbers vs one-pager", ""]
    report.append("  none" if not extra else f"  {extra}")

    CHECK_REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\nWrote: {FIG_CAL.name}, {HTML_OUT.name}, {PDF_OUT.name}")
    ok = (slide_count == 5 and pages == 5 and ratio and abs(ratio - 16/9) < 0.01
          and font_min >= 14 and all(word_counts[i] <= 40 for i in (0,1,2,4))
          and not extra and not bad_colors and stair_ok)
    if not ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
