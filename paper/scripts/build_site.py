"""Assemble the GitHub Pages site for the nanoLoop paper.

Reads paper/site/template.html, fills it from paper/generated/{numbers.json, tables.html} and
paper/refs.bib, and writes a self-contained static site to paper/_site (or the path given as the
first argument) together with the SVG/PNG figures and the built PDF. Standard library only.

    python paper/scripts/make_figures.py   # regenerate figures, tables and numbers
    python paper/scripts/build_site.py     # -> paper/_site
"""
import html
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(PAPER, "_site")

# References shown on the page (the PDF has all of them), in the order they matter to the story.
KEY_REFS = ["shakhvalieva2026limits", "wang2025hrm", "jolicoeur2025trm", "gao2025urm", "dehghani2019ut",
            "graves2016act", "geiping2025recurrent", "saunshi2025latent", "schwarzschild2021think",
            "bansal2022endtoend", "illouz2026resample", "movahedi2026fixed", "you2026adaptive",
            "shi2026input", "karpathy2022nanogpt"]


def parse_bib(path):
    text = open(path, encoding="utf-8").read()
    entries = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", text, re.S):
        fields = {}
        for f in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", m.group(3)):
            fields[f.group(1).lower()] = f.group(2)
        entries[m.group(2).strip()] = fields
    return entries


def clean(s):
    s = re.sub(r"\\['`^\"~]\{?(\w)\}?", r"\1", s)          # accents -> plain letters
    s = s.replace("{\\L}", "Ł").replace("\\L", "Ł").replace("--", "–")
    return re.sub(r"[{}]", "", s).strip()


def authors(s):
    names = [clean(a) for a in s.split(" and ")]
    return names[0] + (" et al." if len(names) > 2 else (" and " + names[1] if len(names) == 2 else ""))


def ref_item(f):
    venue = f.get("booktitle") or f.get("journal") or ""
    arx = f.get("eprint") or (re.search(r"arXiv:(\S+)", f.get("note", "")) or [None, None])[1]
    link = f.get("url") or (f"https://arxiv.org/abs/{arx}" if arx else "")
    title = html.escape(clean(f["title"]))
    title = f'<a href="{html.escape(link)}">{title}</a>' if link else title
    bits = [html.escape(authors(f["author"])), f'<span class="t">{title}</span>']
    if venue:
        bits.append(f"<em>{html.escape(clean(venue))}</em>")
    elif arx:
        bits.append(f"arXiv:{html.escape(arx)}")
    bits.append(html.escape(f.get("year", "")))
    return "<li>" + ", ".join(b for b in bits if b) + ".</li>"


def main():
    gen = os.path.join(PAPER, "generated")
    nums = json.load(open(os.path.join(gen, "numbers.json")))
    bib = parse_bib(os.path.join(PAPER, "refs.bib"))
    nums["nrefs"] = str(len(bib))
    tables = {m.group(1): m.group(0) for m in
              re.finditer(r'<table class="data" id="([^"]+)">.*?</table>', open(os.path.join(gen, "tables.html")).read(), re.S)}
    sha = os.environ.get("GITHUB_SHA") or subprocess.run(["git", "rev-parse", "HEAD"], cwd=PAPER,
                                                         capture_output=True, text=True).stdout.strip()
    page = open(os.path.join(PAPER, "site", "template.html"), encoding="utf-8").read()

    def num(m):
        v = nums[m.group(1)]
        return v.replace("-", "−") if v.startswith("-") else v
    page = re.sub(r"\{\{N:(\w+)\}\}", num, page)
    page = re.sub(r"\{\{TABLE:([\w-]+)\}\}", lambda m: tables[m.group(1)], page)
    page = page.replace("{{REFS}}", "\n".join(ref_item(bib[k]) for k in KEY_REFS))
    page = page.replace("{{SHA}}", sha[:7] or "local")
    left = re.findall(r"\{\{[^}]+\}\}", page)
    if left:
        sys.exit(f"unfilled placeholders: {left}")

    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "figures"))
    for f in sorted(os.listdir(os.path.join(PAPER, "figures"))):
        if f.endswith((".svg", ".png")):
            shutil.copy(os.path.join(PAPER, "figures", f), os.path.join(OUT, "figures", f))
    pdf = os.path.join(PAPER, "nanoloop-paper.pdf")
    if not os.path.exists(pdf):
        sys.exit("paper/nanoloop-paper.pdf missing: build the paper first")
    shutil.copy(pdf, os.path.join(OUT, "nanoloop-paper.pdf"))
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(page)
    open(os.path.join(OUT, ".nojekyll"), "w").close()
    print(f"site written to {OUT} ({len(os.listdir(os.path.join(OUT, 'figures')))} figure files)")


if __name__ == "__main__":
    main()
