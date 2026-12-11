# Generating the PDF

WeasyPrint is not installed in this environment, and no heavy PDF dependency is added for this project. To get the PDF:

1. Open `outputs/one_pager_EN.html` in a browser (Chrome / Edge / Firefox).
2. Press **Ctrl+P** (Cmd+P on macOS).
3. Destination: **Save as PDF**; paper **A4**; margins **Default**.
4. Turn **Headers and footers OFF**.
5. Save as `one_pager_EN.pdf`.

The HTML is self-contained (the chart is embedded as base64), so it prints identically offline. `@media print` sets A4, 18mm margins and hides screen-only elements. If this build environment has a headless Chromium/Edge available, `notebooks/13_render_one_pager.py` uses it only to verify one-page fit — no dependency is installed.
