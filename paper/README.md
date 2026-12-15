# nanoLoop paper

IEEE-style paper describing nanoLoop and every result in `RESULTS.md`. It is published at
<https://adarshj173.github.io/nanoLoop/>, and the PDF is [`nanoloop-paper.pdf`](nanoloop-paper.pdf).

Nothing in the paper is typed by hand: charts, tables and in-text numbers come from
`leaderboard/results/*.json` through `scripts/make_figures.py`.

```bash
pip install -e ".[dev]"                       # from the repo root (matplotlib; Inter font optional)
python paper/scripts/make_figures.py          # figures/, generated/{numbers.tex,tables.tex,tables.html}
cd paper/diagrams && for f in fig_*.tex; do latexmk -pdf "$f"; done && cp fig_*.pdf ../figures/ && cd -   # TikZ diagrams
cd paper && latexmk -pdf nanoloop.tex && cp nanoloop.pdf nanoloop-paper.pdf && cd -
python paper/scripts/build_site.py            # static site in paper/_site
```

| Path | Contents |
|---|---|
| `nanoloop.tex`, `refs.bib` | Paper source (IEEEtran conference) and the 33 references |
| `diagrams/` | TikZ sources for the architecture, loop-cell, data-flow and protocol diagrams |
| `figures/` | Every figure as PDF (for LaTeX), SVG (for the web page) and PNG |
| `generated/` | Tables and number macros written by `make_figures.py` |
| `scripts/` | `make_figures.py` (charts, tables, numbers) and `build_site.py` (web page) |
| `site/template.html` | The web page template; `.github/workflows/pages.yml` builds and deploys it |
