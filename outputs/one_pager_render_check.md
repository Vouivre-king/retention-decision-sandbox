# One-pager render check (D8-1)

- MD body lines: 14; HTML body lines: 14; tag-stripped diff: **PASS**
- Figure annotations vs breakeven_cap(): **PASS**
- Figure caption (md comment == HTML figcaption): **PASS**
  - md: 'Required response quality rises with budget: £2k→0.034, £8k→0.065, £20k→0.105.'
  - html: 'Required response quality rises with budget: £2k→0.034, £8k→0.065, £20k→0.105.'
  - £2k: computed 0.033884 → label 0.034
  - £8k: computed 0.064694 → label 0.065
  - £20k: computed 0.104860 → label 0.105
- Single-page fit: **PASS** (1 page(s), via msedge.exe)

## Tag-stripped paragraph diff

  No differences — every md paragraph appears verbatim in HTML.
