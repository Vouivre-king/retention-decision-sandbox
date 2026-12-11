# Story deck render check (D8-2)

- Slides in HTML: **5** (expect 5) — PASS
- PDF pages: **5** (expect 5) — PASS via msedge.exe
- PDF MediaBox aspect: **1.7778** (16:9 = 1.7778) — PASS
- Font floor: min **14.0pt** / max 40.0pt (body >= 14pt) — PASS
- Word cap per slide (1,2,3,5 <= 40): [28, 24, 26, 14, 33] — PASS
- Numbers: every deck number present in one_pager_EN.md — PASS
- Colors: 9 hex codes, all in existing theme — PASS; unexpected=[]
- Stair chart byte-identical to approved figure — PASS

## Real-data calendar figure (replaces synthetic cohort_heatmap.png)

  - June cutoff: n=4,322, 90-day churn 63.93% → shown 63.9%
  - September cutoff: n=4,313, 90-day churn 49.50% → shown 49.5%

## Number sets per slide

  - slide 1: [2.0, 5861.0, 8000.0, 1070000.0]
  - slide 2: [-435.0, 0.065, 0.118, 49.5, 63.9, 90.0]
  - slide 3: [0.64, 0.77]
  - slide 4: [0.034, 0.065, 0.105, 2000.0, 5000.0, 8000.0, 20000.0]
  - slide 5: [-0.15, 0.5, 6.24]

## Excess numbers vs one-pager

  none
