"""Regenerate every chart, table and number in the nanoLoop paper from leaderboard/results/*.json.

    python paper/scripts/make_figures.py

Writes paper/figures/*.pdf (for LaTeX), paper/figures/*.svg (for the web page), and
paper/generated/{numbers.tex, tables.tex, tables.html}. Nothing in the paper is typed by hand:
every accuracy, delta, FLOP count and seed count comes from the same JSON files that RESULTS.md uses.
"""
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
ROOT = os.path.dirname(PAPER)
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from nanoloop.presets import LABELS  # noqa: E402
from nanoloop.report import load_results, verdict  # noqa: E402
from nanoloop.flops import fmt as fmt_flops  # noqa: E402

FIG = os.path.join(PAPER, "figures")
GEN = os.path.join(PAPER, "generated")
os.makedirs(FIG, exist_ok=True)
os.makedirs(GEN, exist_ok=True)

# ------------------------------------------------------------------ style
# Palette: dense baselines are neutral grays (reference), the three loop models take the first three
# categorical slots of a CVD-validated palette (blue, orange, aqua), which pass the all-pairs check.
COL = {
    "dense_param": "#b3b3b3",
    "dense_flop": "#4d4d4d",
    "loop_naive": "#257de0",
    "loop_stab": "#f47230",
    "loop_deepsup": "#00a888",
}
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
MODELS = ["dense_param", "dense_flop", "loop_naive", "loop_stab", "loop_deepsup"]
LOOPS = ["loop_naive", "loop_stab", "loop_deepsup"]
SHORT = {"dense_param": "Dense-Param", "dense_flop": "Dense-FLOP", "loop_naive": "Loop-Naive",
         "loop_stab": "Loop-Stab", "loop_deepsup": "Loop-DeepSup"}
SPLIT_LABEL = {"id": "ID", "ood": "OOD", "ood_h1": "OOD +1", "ood_h2": "OOD +2", "ood_h3": "OOD +3",
               "ood_h10": "OOD +10", "ood_n5": "OOD n=5"}
TASK_LABEL = {"arithmetic": "Arithmetic", "gol": "Game of Life", "maze": "Maze"}

_font = "DejaVu Sans"
for f in font_manager.findSystemFonts():
    if os.path.basename(f) in ("Inter-Regular.otf", "Inter-Regular.ttf"):
        _font = "Inter"
        for g in font_manager.findSystemFonts():
            if "Inter" in os.path.basename(g):
                font_manager.fontManager.addfont(g)
        break
plt.rcParams.update({
    "font.family": _font, "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "svg.fonttype": "path", "lines.linewidth": 1.6, "lines.markersize": 4,
    "axes.titleweight": "semibold", "axes.titlelocation": "left",
})
COLW, FULLW = 3.45, 7.1   # IEEE column / page widths in inches


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".svg"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=220)
    plt.close(fig)
    print("wrote", name)


def mean(xs):
    return st.mean(xs)


def sd(xs):
    return st.stdev(xs) if len(xs) > 1 else 0.0


# ------------------------------------------------------------------ data
CORE = defaultdict(list)          # (task, variant) -> runs
for r in load_results("train", experiment="core"):
    CORE[(r["task"], r["tags"]["variant"])].append(r)
for k in CORE:
    CORE[k].sort(key=lambda r: r["seed"])
SPLITS = {t: list(CORE[(t, "dense_flop")][0]["metrics"]) for t in ("arithmetic", "gol", "maze")}


def paired(a, b, split):
    A = {r["seed"]: r["metrics"][split] for r in a}
    B = {r["seed"]: r["metrics"][split] for r in b}
    return [A[s] - B[s] for s in sorted(set(A) & set(B))]


HEAD = []   # task, split, variant, deltas, verdict, model runs, dense runs
for t in ("arithmetic", "gol", "maze"):
    for v in LOOPS:
        if (t, v) not in CORE:
            continue
        for s in SPLITS[t]:
            dl = paired(CORE[(t, v)], CORE[(t, "dense_flop")], s)
            HEAD.append((t, s, v, dl, verdict(dl, 2.5)))

TTC = defaultdict(lambda: defaultdict(dict))   # (task, var) -> (split, method, mult) -> seed -> acc
TTC_FLOPS, TTC_HALT = defaultdict(list), defaultdict(list)
for r in load_results("ttc"):
    key = (r["tags"]["task"], r["tags"].get("variant", "loop_stab"))
    for row in r["rows"]:
        k = (row["split"], row["method"], row["mult"])
        TTC[key][k][r["tags"]["seed"]] = row["acc"]
        TTC_FLOPS[key + k].append(row["flops_ratio"])
        if "halt_frac" in row:
            TTC_HALT[key + k].append(row["halt_frac"])

STAB = {}
for r in load_results("stability"):
    for name, run in r["runs"].items():
        STAB[(r["tags"]["task"], name)] = run

ABL = {r["tags"]["variant"]: r for r in load_results("train", experiment="stab_ablation")}
for v in ("loop_naive", "loop_stab"):
    ABL[v] = next(r for r in CORE[("gol", v)] if r["seed"] == 0)

H2 = defaultdict(lambda: defaultdict(dict))
for r in load_results("train", experiment="h2"):
    H2[r["task"]][r["tags"]["arm"]][r["seed"]] = r
GATE = load_results("gate")
HORIZON = load_results("train", experiment="horizon")
BATCH = load_results("train", experiment="batch")
RERUN = load_results("train", experiment="rerun")


# ------------------------------------------------------------------ F1: Game of Life accuracy by split
def fig_gol_splits():
    t = "gol"
    splits = SPLITS[t]
    fig, ax = plt.subplots(figsize=(FULLW, 2.25))
    n = len(MODELS)
    w = 0.8 / n
    for i, v in enumerate(MODELS):
        runs = CORE[(t, v)]
        for j, s in enumerate(splits):
            vals = [r["metrics"][s] for r in runs]
            x = j + (i - (n - 1) / 2) * w
            ax.bar(x, mean(vals), w * 0.86, color=COL[v], zorder=2, label=LABELS[v] if j == 0 else None)
            ax.errorbar(x, mean(vals), yerr=sd(vals), color=INK, lw=0.8, capsize=1.6, capthick=0.8, zorder=3)
            ax.scatter([x] * len(vals), vals, s=5, color="white", edgecolor=INK, linewidth=0.4, zorder=4)
    ax.set_xticks(range(len(splits)))
    ax.set_xticklabels(["In-distribution (k ≤ 4)", "1 step past", "2 steps past", "3 steps past",
                        "10 steps past"])
    ax.set_ylabel("Exact-match accuracy (%)")
    ax.set_ylim(0, 70)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.16), handlelength=1.2, columnspacing=1.4)
    ax.tick_params(axis="x", length=0)
    save(fig, "fig_gol_splits")


# ------------------------------------------------------------------ F2: paired deltas vs Dense-FLOPMatched
def fig_delta_forest():
    rows = [h for h in HEAD]
    fig, ax = plt.subplots(figsize=(COLW, 4.7))
    ys, labels = [], []
    y = 0
    last_task = None
    for t, s, v, dl, vd in rows:
        if last_task and t != last_task:
            y += 0.7
        last_task = t
        m, e = mean(dl), sd(dl)
        filled = vd == "WIN"
        ax.errorbar(m, -y, xerr=e, color=COL[v], lw=1.1, capsize=0, zorder=3)
        ax.scatter(m, -y, s=22, marker="o", zorder=4, color=COL[v] if filled else "white",
                   edgecolor=COL[v] if not filled else INK, linewidth=1.0 if not filled else 0.6)
        if vd == "LOSS":
            ax.scatter(m, -y, s=22, marker="x", color=INK, zorder=5, linewidth=0.9)
        ys.append(-y)
        labels.append(f"{TASK_LABEL[t][:5] if t != 'gol' else 'GoL'} {SPLIT_LABEL[s]} · {SHORT[v].replace('Loop-', '')}")
        y += 1
    ax.axvline(0, color=INK2, lw=0.7, zorder=1)
    ax.axvline(2.5, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.axvline(-2.5, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=6)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, color=GRID)
    ax.set_xlabel("Paired Δ accuracy vs. Dense-FLOPMatched (points, mean ± 1 s.d.)")
    ax.set_xlim(-80, 60)
    handles = [Line2D([], [], marker="o", ls="", color=COL[v], markersize=4.5, label=SHORT[v]) for v in LOOPS]
    handles += [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK2, markersize=4.5,
                       label="no clear diff."),
                Line2D([], [], marker="o", ls="", markerfacecolor=INK2, markeredgecolor=INK, markersize=4.5,
                       label="WIN"),
                Line2D([], [], marker="x", ls="", color=INK, markersize=4.5, label="LOSS")]
    ax.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.42, 1.0), fontsize=6.3,
              handletextpad=0.2, columnspacing=0.9)
    save(fig, "fig_delta_forest")


# ------------------------------------------------------------------ F3: maze per-seed
def fig_maze_seeds():
    t = "maze"
    vs = ["dense_flop", "loop_naive", "loop_stab", "loop_deepsup"]
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 2.2), sharey=True)
    for ax, s in zip(axes, SPLITS[t]):
        for i, v in enumerate(vs):
            runs = CORE[(t, v)]
            vals = [r["metrics"][s] for r in runs]
            seeds = [r["seed"] for r in runs]
            xs = [i + (sd_ - 2) * 0.085 for sd_ in seeds]
            ax.hlines(mean(vals), i - 0.3, i + 0.3, color=INK2, lw=0.9, zorder=2)
            ax.scatter(xs, vals, s=16, color=COL[v], edgecolor="white", linewidth=0.5, zorder=3)
            for x_, y_, sd_ in zip(xs, vals, seeds):
                if y_ < 30 and s == "id":
                    ax.annotate(f"seed {sd_}", (x_, y_), xytext=(4, -1), textcoords="offset points",
                                fontsize=5.8, color=INK2)
        ax.set_xticks(range(len(vs)))
        ax.set_xticklabels(["Dense", "Naive", "Stab", "DeepSup"], rotation=0, fontsize=6.3)
        ax.tick_params(axis="x", length=0)
        ax.set_title(SPLIT_LABEL[s] if s != "id" else "ID (sizes 2–4)", fontsize=7.5)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("Exact path accuracy (%)")
    axes[1].set_title("OOD (size 5)", fontsize=7.5)
    save(fig, "fig_maze_seeds")


# ------------------------------------------------------------------ F4: test-time compute curves
METHODS = [("blind", "Blind deeper looping", INK), ("consistency", "Perturbation consistency", "#257de0"),
           ("resample_y", "Resample answer y", "#f47230"), ("resample_z", "Resample latent z", "#00a888"),
           ("contraction@q0.5", "Contraction halting (calibrated)", "#6a4ce2"),
           ("contraction", "Contraction halting (ε = 0.01)", "#6a4ce2")]


def fig_ttc():
    panels = [("gol", "loop_naive", "ood_h1"), ("gol", "loop_stab", "ood_h1"), ("gol", "loop_deepsup", "ood_h1"),
              ("maze", "loop_naive", "ood_n5"), ("maze", "loop_stab", "ood_n5"), ("maze", "loop_deepsup", "ood_n5")]
    fig, axes = plt.subplots(2, 3, figsize=(FULLW, 3.6))
    for ax, (t, v, s) in zip(axes.flat, panels):
        d = TTC[(t, v)]
        mults = sorted({k[2] for k in d})
        for meth, lab, c in METHODS:
            if (s, meth, 1) not in d:
                continue
            xs = [mean(TTC_FLOPS[(t, v, s, meth, m)]) for m in mults]
            ys = [mean(d[(s, meth, m)].values()) for m in mults]
            ls = "-" if meth != "contraction" else (0, (3, 2))
            ax.plot(xs, ys, marker="o", ms=3.2, color=c, ls=ls, lw=1.3, zorder=3 if meth == "blind" else 2)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xticklabels(["1×", "2×", "4×", "8×"])
        ax.set_title(f"{'GoL' if t == 'gol' else 'Maze'} {SPLIT_LABEL[s]} · {SHORT[v]}", fontsize=7.3)
        ax.grid(axis="x", visible=True, color=GRID)
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy (%)")
    for ax in axes[1]:
        ax.set_xlabel("Inference FLOPs spent (× one base pass)")
    handles = [Line2D([], [], color=c, marker="o", ms=3.2, lw=1.3, ls="-" if m != "contraction" else (0, (3, 2)),
                      label=lab) for m, lab, c in METHODS]
    fig.legend(handles=handles, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.04), fontsize=6.4,
               columnspacing=1.1, handlelength=1.8)
    fig.tight_layout(h_pad=1.0, w_pad=1.0)
    save(fig, "fig_ttc")


# ------------------------------------------------------------------ F5: stabilizer ablation
def fig_ablation():
    order = ["loop_naive", "naive_bound", "naive_gate", "naive_cdrop", "naive_noise", "loop_stab"]
    names = ["Loop-Naive", "+ bounded update", "+ learned gate", "+ consist. dropout", "+ state noise",
             "All four (Loop-Stab)"]
    base = ABL["loop_naive"]["metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 2.1), sharey=True)
    for ax, (title, keys) in zip(axes, [("In-distribution", ["id"]), ("OOD +1/+2/+3 (mean)", ["ood_h1", "ood_h2", "ood_h3"])]):
        for i, v in enumerate(order):
            m = ABL[v]["metrics"]
            val = mean([m[k] for k in keys])
            c = COL["loop_naive"] if v == "loop_naive" else (COL["loop_stab"] if v == "loop_stab" else "#5b9be6")
            ax.barh(-i, val, 0.68, color=c, zorder=2)
            if val > 14:
                ax.text(val - 1.2, -i, f"{val:.1f}", va="center", ha="right", fontsize=6.1,
                        color="white" if v != "loop_naive_light" else INK, fontweight="semibold", zorder=4)
            else:
                ax.text(val + 1.2, -i, f"{val:.1f}", va="center", fontsize=6.1, color=INK, zorder=4)
        ax.axvline(mean([base[k] for k in keys]), color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.set_title(title, fontsize=7.3)
        ax.set_xlim(0, 75)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([-i for i in range(len(order))])
    axes[0].set_yticklabels(names, fontsize=6.5)
    axes[0].set_xlabel("Accuracy (%)")
    axes[1].set_xlabel("Accuracy (%)")
    save(fig, "fig_ablation")


# ------------------------------------------------------------------ F6: 64-cycle behaviour
def fig_stability():
    fig, axes = plt.subplots(1, 4, figsize=(FULLW, 1.95))
    for ax, t in zip(axes[:3], ("arithmetic", "gol", "maze")):
        for v in LOOPS:
            run = STAB.get((t, v))
            if not run or "acc_vs_steps" not in run:
                continue
            cyc = sorted(int(k.split("_")[1]) for k in run["acc_vs_steps"])
            ys = [run["acc_vs_steps"][f"cycles_{c}"]["id"] for c in cyc]
            ax.plot(cyc, ys, marker="o", ms=3, color=COL[v], label=SHORT[v])
        ax.set_xscale("log", base=2)
        ax.set_xticks([4, 8, 16, 32, 64])
        ax.set_xticklabels(["4", "8", "16", "32", "64"])
        ax.set_title(f"{TASK_LABEL[t]}: ID accuracy", fontsize=7.3)
        ax.set_xlabel("H-cycles at test time (trained at 4)")
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].legend(loc="lower left", fontsize=6.3, handlelength=1.2)
    ax = axes[3]
    for name, lab, c, ls in [("untrained_accum", "accum (z+f)", "#ec4647", "-"),
                             ("untrained_stabilized", "stabilized", COL["loop_stab"], "-"),
                             ]:
        run = STAB[("gol", name)]
        ax.plot(range(1, len(run["norm"]) + 1), run["norm"], color=c, ls=ls, label=lab)
    ax.set_yscale("log")
    ax.set_ylim(80, 2e4)
    ax.set_yticks([1e2, 1e3, 1e4])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("H-cycle")
    ax.set_ylabel(r"$\|z_H\|$, untrained model (GoL)")
    ax.set_title("State norm, untrained", fontsize=7.3)
    ax.legend(fontsize=6.3, loc="upper left")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_stability")


# ------------------------------------------------------------------ F7: what each model costs
def fig_cost():
    t = "gol"
    ref = CORE[(t, "dense_flop")][0]
    metrics = [("Parameters", "params"), ("Forward FLOPs\nper example", "inference_flops_per_sample"),
               ("Training FLOPs\n(total)", "train_flops")]
    vs = ["dense_param", "dense_flop", "loop_naive"]
    names = ["Dense-ParamMatched", "Dense-FLOPMatched", "Every loop model"]
    fig, ax = plt.subplots(figsize=(COLW, 1.9))
    w = 0.26
    for i, v in enumerate(vs):
        r = CORE[(t, v)][0]
        for j, (lab, key) in enumerate(metrics):
            val = r[key] / ref[key]
            x = j + (i - 1) * w
            ax.bar(x, val, w * 0.88, color=COL[v], zorder=2, label=names[i] if j == 0 else None)
            raw = r[key]
            txt = f"{raw / 1e6:.1f}M" if key == "params" else fmt_flops(raw)
            ax.text(x, val + 0.03, txt, ha="center", fontsize=5.6, color=INK)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([m[0] for m in metrics])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Relative to Dense-FLOPMatched")
    ax.set_ylim(0, 1.25)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=6.2, columnspacing=0.9,
              handlelength=1.0)
    save(fig, "fig_cost")


# ------------------------------------------------------------------ F8: gradient horizon
def fig_horizon():
    core = next(r for r in CORE[("arithmetic", "loop_stab")] if r["seed"] == 0)
    items = [((r["tags"]["k_l"], r["tags"]["k_h"]), r) for r in HORIZON] + [((2, 2), core)]
    items.sort(key=lambda x: x[1]["train_flops"] + (0.01 if x[0] == (2, 2) else 0))
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.8))
    for ax, s, title in [(axes[0], "id", "ID"), (axes[1], "ood", "OOD (values 102–201)")]:
        xs = [r["train_flops"] / 1e15 for _, r in items]
        ys = [r["metrics"][s] for _, r in items]
        ax.plot(xs, ys, color=COL["loop_stab"], marker="o", ms=3.5, lw=1.1)
        for (kl, kh), r in items:
            name = "full" if kl == 0 else f"({kl},{kh})"
            ax.annotate(name, (r["train_flops"] / 1e15, r["metrics"][s]), xytext={"(1,3)": (3, -9), "(1,1)": (4, -9)}.get(name, (3, 3)),
                        textcoords="offset points", fontsize=5.8, color=INK2)
        ax.set_title(f"Arithmetic {title}", fontsize=7.3)
        ax.set_xlabel("Training FLOPs (×10¹⁵)")
    axes[0].set_ylabel("Accuracy (%)")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_horizon")


# ------------------------------------------------------------------ F9: H2 distillation
def fig_h2():
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.9), sharey=True)
    for ax, t in zip(axes, ("arithmetic", "gol")):
        arms = H2[t]
        seeds = sorted(set(arms["distill"]) & set(arms["extra"]))
        for s in seeds:
            a, b = arms["extra"][s]["metrics"]["id"], arms["distill"][s]["metrics"]["id"]
            ax.plot([0, 1], [a, b], color=INK2, lw=0.8, zorder=1)
            ax.scatter([0], [a], s=18, color=COL["dense_flop"], zorder=2)
            ax.scatter([1], [b], s=18, color=COL["loop_stab"], zorder=2)
            ax.annotate(f"s{s}", (1, b), xytext=(4, -2), textcoords="offset points", fontsize=5.8, color=INK2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Standard\ntraining", "Deep→shallow\ndistillation"], fontsize=6.4)
        ax.set_xlim(-0.35, 1.45)
        ax.tick_params(axis="x", length=0)
        ax.set_title(f"{TASK_LABEL[t]} ID", fontsize=7.3)
    axes[0].set_ylabel("Accuracy (%), same extra FLOPs")
    axes[0].set_ylim(-3, 62)
    save(fig, "fig_h2")


# ------------------------------------------------------------------ tables (LaTeX + HTML) and numbers
def pm(xs, d=1):
    xs = list(xs)
    if len(xs) == 1:
        return f"{xs[0]:.{d}f}"
    return f"{mean(xs):.{d}f} ± {sd(xs):.{d}f}"


def tex_pm(xs, d=1):
    return pm(xs, d).replace("±", r"$\pm$")


def tables():
    tex, html = [], []
    # --- core table
    tex.append(r"% auto-generated by paper/scripts/make_figures.py -- do not edit")
    tex.append(r"\newcommand{\coretable}{%")
    tex.append(r"\begin{tabular}{@{}l r r r c@{\hspace{4pt}}c c c c c@{}}")
    tex.append(r"\toprule")
    html.append('<table class="data" id="tab-core"><caption>Core results: exact-match accuracy (%), mean ± s.d. over seeds. '
                'Every loop model has the parameter count of Dense-ParamMatched and the forward FLOPs of Dense-FLOPMatched.</caption>')
    html.append("<thead><tr><th>Model</th><th>Params</th><th>Fwd FLOPs/ex</th><th>Train FLOPs</th><th>Seeds</th>"
                "<th>ID</th><th>OOD 1</th><th>OOD 2</th><th>OOD 3</th><th>OOD 4</th></tr></thead><tbody>")
    for t in ("arithmetic", "gol", "maze"):
        splits = SPLITS[t]
        hdr = " & ".join(SPLIT_LABEL[s] for s in splits)
        pad = " &" * (5 - len(splits))
        tex.append(r"\multicolumn{10}{@{}l}{\textit{" + TASK_LABEL[t] + r"}}\\")
        tex.append(r"Model & Params & Fwd/ex & Train & $n$ & " + hdr + pad + r"\\ \midrule")
        html.append(f'<tr class="group"><th colspan="10">{TASK_LABEL[t]} <span class="muted">({", ".join(SPLIT_LABEL[s] for s in splits)})</span></th></tr>')
        for v in MODELS:
            rs = CORE.get((t, v))
            if not rs:
                continue
            best = {s: max(mean([r["metrics"][s] for r in CORE[(t, u)]]) for u in MODELS if (t, u) in CORE) for s in splits}
            cells_t, cells_h = [], []
            for s in splits:
                vals = [r["metrics"][s] for r in rs]
                b = abs(mean(vals) - best[s]) < 1e-9
                cells_t.append((r"\textbf{" + tex_pm(vals) + "}") if b else tex_pm(vals))
                cells_h.append(f"<td{' class=best' if b else ''}>{pm(vals)}</td>")
            r0 = rs[0]
            tex.append(f"{LABELS[v]} & {r0['params'] / 1e6:.2f}M & {fmt_flops(r0['inference_flops_per_sample'])} & "
                       f"{fmt_flops(mean([r['train_flops'] for r in rs]))} & {len(rs)} & " + " & ".join(cells_t) + pad + r"\\")
            html.append(f"<tr><td class=model><span class=sw style='background:{COL[v]}'></span>{LABELS[v]}</td>"
                        f"<td>{r0['params'] / 1e6:.2f}M</td><td>{fmt_flops(r0['inference_flops_per_sample'])}</td>"
                        f"<td>{fmt_flops(mean([r['train_flops'] for r in rs]))}</td><td>{len(rs)}</td>"
                        + "".join(cells_h) + "<td></td>" * (5 - len(splits)) + "</tr>")
        tex.append(r"\midrule" if t != "maze" else r"\bottomrule")
    tex.append(r"\end{tabular}}")
    html.append("</tbody></table>")

    # --- headline deltas (only splits where something interesting happens: all of them, compact)
    tex.append(r"\newcommand{\headtable}{%")
    tex.append(r"\begin{tabular}{@{}l l r r r l@{}}")
    tex.append(r"\toprule Task & Split & Model & $\Delta$ (pts) & $n$ & Verdict\\ \midrule")
    html.append('<table class="data" id="tab-head"><caption>Each loop model against Dense-FLOPMatched: paired per-seed Δ '
                '(model − dense), mean ± s.d. WIN requires mean Δ ≥ 2.5, every seed positive, and mean Δ &gt; 2 s.d.</caption>')
    html.append("<thead><tr><th>Task</th><th>Split</th><th>Model</th><th>Δ (pts)</th><th>Seeds</th><th>Verdict</th></tr></thead><tbody>")
    last = None
    for t, s, v, dl, vd in HEAD:
        if last and last != t:
            tex.append(r"\midrule")
        last = t
        vtex = {"WIN": r"\textbf{WIN}", "LOSS": r"\textit{LOSS}"}.get(vd, "no clear diff.")
        tex.append(f"{TASK_LABEL[t]} & {SPLIT_LABEL[s]} & {SHORT[v]} & {tex_pm(dl)} & {len(dl)} & {vtex}" + r"\\")
        cls = {"WIN": "win", "LOSS": "loss"}.get(vd, "")
        html.append(f"<tr class='{cls}'><td>{TASK_LABEL[t]}</td><td>{SPLIT_LABEL[s]}</td><td class=model><span class=sw style='background:{COL[v]}'></span>{SHORT[v]}</td>"
                    f"<td>{pm(dl)}</td><td>{len(dl)}</td><td>{vd if vd in ('WIN', 'LOSS') else 'no clear difference'}</td></tr>")
    tex.append(r"\bottomrule\end{tabular}}")
    html.append("</tbody></table>")

    # --- ablation
    order = ["loop_naive", "naive_bound", "naive_gate", "naive_cdrop", "naive_noise", "loop_stab"]
    names = ["Loop-Naive", "+ bounded update", "+ learned gate", "+ consist. dropout", "+ state noise",
             "All four (Loop-Stab)"]
    splits = SPLITS["gol"]
    base = ABL["loop_naive"]["metrics"]
    tex.append(r"\newcommand{\abltable}{%")
    tex.append(r"\begin{tabular}{@{}l r r r r r r@{}}")
    tex.append(r"\toprule Variant & " + " & ".join(SPLIT_LABEL[s] for s in splits) + r" & $\bar\Delta$\\ \midrule")
    html.append('<table class="data" id="tab-abl"><caption>Stabilizer ablation on Game of Life (seed 0): Loop-Naive plus one '
                'stabilizer at a time. Δ̄ is the mean change over the five splits.</caption><thead><tr><th>Variant</th>'
                + "".join(f"<th>{SPLIT_LABEL[s]}</th>" for s in splits) + "<th>Δ̄</th></tr></thead><tbody>")
    for v, nm in zip(order, names):
        m = ABL[v]["metrics"]
        dl = mean([m[k] - base[k] for k in splits])
        tex.append(nm + " & " + " & ".join(f"{m[k]:.1f}" for k in splits) + f" & {dl:+.1f}" + r"\\")
        html.append(f"<tr><td>{nm}</td>" + "".join(f"<td>{m[k]:.1f}</td>" for k in splits) + f"<td>{dl:+.1f}</td></tr>")
    tex.append(r"\bottomrule\end{tabular}}")
    html.append("</tbody></table>")

    # --- H2
    tex.append(r"\newcommand{\htwotable}{%")
    tex.append(r"\begin{tabular}{@{}l c r r r r@{}}")
    tex.append(r"\toprule Task & Seed & Extra FLOPs & ID distill / std. & $\Delta_{\mathrm{ID}}$ & $\Delta_{\mathrm{OOD}}$\\ \midrule")
    html.append('<table class="data" id="tab-h2"><caption>Deep-to-shallow self-distillation (H2) on Loop-Stabilized. Both arms '
                'continue the same checkpoint with identical extra training FLOPs (teacher passes included). '
                'Δ_OOD is the mean over OOD splits.</caption><thead><tr><th>Task</th><th>Seed</th><th>Extra FLOPs</th>'
                '<th>ID distill / standard</th><th>Δ ID</th><th>Δ OOD</th></tr></thead><tbody>')
    for t in ("arithmetic", "gol"):
        arms = H2[t]
        for s in sorted(set(arms["distill"]) & set(arms["extra"])):
            a, b = arms["distill"][s], arms["extra"][s]
            oods = [k for k in a["metrics"] if k.startswith("ood")]
            dood = mean([a["metrics"][k] - b["metrics"][k] for k in oods])
            did = a["metrics"]["id"] - b["metrics"]["id"]
            tex.append(f"{TASK_LABEL[t]} & {s} & {fmt_flops(a['train_flops_this_run'])} & "
                       f"{a['metrics']['id']:.1f} / {b['metrics']['id']:.1f} & {did:+.1f} & {dood:+.1f}" + r"\\")
            html.append(f"<tr><td>{TASK_LABEL[t]}</td><td>{s}</td><td>{fmt_flops(a['train_flops_this_run'])}</td>"
                        f"<td>{a['metrics']['id']:.1f} / {b['metrics']['id']:.1f}</td><td>{did:+.1f}</td><td>{dood:+.1f}</td></tr>")
    tex.append(r"\bottomrule\end{tabular}}")
    html.append("</tbody></table>")

    # --- H1 summary table: for each (task, model, OOD split), best search method at any budget vs blind and vs 1x
    from nanoloop.make_report import H1_THRESHOLD, PRIMARY
    rows = []
    n_cmp = n_win_blind = 0
    beat1, wins = [], []
    for (t, v), d in TTC.items():
        mults = sorted({k[2] for k in d})
        for s in PRIMARY[t]:
            if (s, "blind", 1) not in d:
                continue
            b1 = d[(s, "blind", 1)]
            for meth in sorted({k[1] for k in d}):
                for m in mults:
                    if m == 1 or (s, meth, m) not in d:
                        continue
                    acc = d[(s, meth, m)]
                    d1 = [acc[x] - b1[x] for x in sorted(set(acc) & set(b1))]
                    if meth != "blind":
                        bl = d[(s, "blind", m)]
                        dl = [acc[x] - bl[x] for x in sorted(set(acc) & set(bl))]
                        n_cmp += 1
                        if verdict(dl, H1_THRESHOLD) == "WIN":
                            wins.append((t, v, s, meth, m, dl))
                    if verdict(d1, H1_THRESHOLD) == "WIN":
                        beat1.append((t, v, s, meth, m, d1))
    tex.append(r"\newcommand{\honetable}{%")
    tex.append(r"\begin{tabular}{@{}l l l r r@{}}")
    tex.append(r"\toprule Setting & Method & Budget & Beats & $\Delta$ (pts)\\ \midrule")
    html.append('<table class="data" id="tab-h1"><caption>Every test-time search setting that passed the win rule (threshold +3.0). '
                'No setting beats both blind looping at the same budget and stopping at 1×.</caption><thead><tr><th>Setting</th>'
                '<th>Method</th><th>Budget</th><th>Beats</th><th>Δ (pts)</th></tr></thead><tbody>')
    for kind, lst in (("blind", wins), ("1×", beat1)):
        for t, v, s, meth, m, dl in lst:
            setting = f"{'GoL' if t == 'gol' else TASK_LABEL[t]} {SPLIT_LABEL[s]} · {SHORT[v]}"
            meth_t = r"\texttt{" + meth.replace("_", r"\_") + "}"
            tex.append(f"{setting.replace(' · ', ', ')} & {meth_t} & {m}$\\times$ & {kind.replace('×', r'$\times$')} & {tex_pm(dl)}" + r"\\")
            html.append(f"<tr><td>{setting}</td><td><code>{meth}</code></td><td>{m}×</td><td>{kind}</td><td>{pm(dl)}</td></tr>")
    tex.append(r"\bottomrule\end{tabular}}")
    html.append("</tbody></table>")

    # --- numbers used in the prose
    N = {}
    gl = {(t, s, v): (dl, vd) for t, s, v, dl, vd in HEAD}

    def dm(t, s, v):
        dl = gl[(t, s, v)][0]
        return f"{mean(dl):+.1f}", f"{sd(dl):.1f}"
    for t, s, v in [("gol", "ood_h1", "loop_deepsup"), ("gol", "ood_h2", "loop_deepsup"), ("gol", "ood_h3", "loop_deepsup"),
                    ("gol", "ood_h1", "loop_naive"), ("gol", "ood_h3", "loop_naive"), ("gol", "id", "loop_naive"),
                    ("gol", "ood_h2", "loop_naive"), ("gol", "id", "loop_stab"), ("arithmetic", "id", "loop_stab"),
                    ("arithmetic", "id", "loop_naive"), ("arithmetic", "ood", "loop_naive"),
                    ("maze", "ood_n5", "loop_stab"), ("maze", "ood_n5", "loop_naive"), ("maze", "ood_n5", "loop_deepsup"),
                    ("maze", "id", "loop_stab")]:
        m_, s_ = dm(t, s, v)
        key = (t + s + v).replace("_", "").replace("loop", "").replace("arithmetic", "arith").replace("ood", "o")
        N["d" + key] = m_
        N["s" + key] = s_
    p_loop = CORE[("gol", "loop_naive")][0]["params"]
    p_dense = CORE[("gol", "dense_flop")][0]["params"]
    N["paramratio"] = f"{p_dense / p_loop:.0f}"
    N["trainratio"] = f"{100 * CORE[('gol', 'loop_naive')][0]['train_flops'] / CORE[('gol', 'dense_flop')][0]['train_flops']:.0f}"
    N["nwinsblind"] = str(len(wins))
    N["nbeatone"] = str(len(beat1))
    N["ncmp"] = str(n_cmp)
    N["bestbeatone"] = pm(max(beat1, key=lambda w: mean(w[5]))[5]) if beat1 else "--"
    g = GATE[0]
    N["gatemean"] = f"{g['mean']:+.1f}"
    gpu_h = sum(r["wall_sec"] for r in load_results("train") if r.get("device", "cpu") != "cpu") / 3600
    N["trainhours"] = f"{gpu_h:.2f}"
    n_json = len([f for f in os.listdir(os.path.join(ROOT, "leaderboard", "results")) if f.endswith(".json")])
    N["njson"] = str(n_json)
    # calibrated contraction: compute spent at the 8x budget (median-calibrated threshold), all v0.2 settings
    spent = [mean(TTC_FLOPS[k]) for k in TTC_FLOPS if k[3] == "contraction@q0.5" and k[4] == 8]
    N["contrlo"], N["contrhi"] = f"{min(spent):.1f}", f"{max(spent):.1f}"
    gaps = []
    for (t, v), d in TTC.items():
        for (s, meth, m), acc in d.items():
            if meth == "contraction@q0.5" and m == 8:
                bl = d[(s, "blind", 8)]
                gaps.append(abs(mean([acc[x] - bl[x] for x in acc if x in bl])))
    N["contrgap"] = f"{max(gaps):.1f}"
    rr = defaultdict(list)   # same seed, same config, retrained: run-to-run noise from bf16 + torch.compile
    for r in RERUN:
        orig = next((c for c in CORE[(r["task"], r["tags"]["variant"])] if c["seed"] == r["seed"]), None)
        if orig:
            for k in r["metrics"]:
                rr[(r["task"], "id" if k == "id" else "ood")].append(abs(r["metrics"][k] - orig["metrics"][k]))
    N["rerunidmax"] = f"{max(rr[('gol', 'id')] + rr[('maze', 'id')]):.1f}"
    N["rerungolood"] = f"{max(rr[('gol', 'ood')]):.1f}"
    N["rerunmazeood"] = f"{max(rr[('maze', 'ood')]):.1f}"
    N["nrerun"] = str(len(RERUN))
    lines = [r"% auto-generated by paper/scripts/make_figures.py -- do not edit"]
    digits = str.maketrans({"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
                            "6": "six", "7": "seven", "8": "eight", "9": "nine"})
    for k, v in sorted(N.items()):
        # LaTeX command names may only contain letters, so digits are spelled out (h1 -> hone)
        lines.append(f"\\newcommand{{\\n{k.translate(digits)}}}{{{v.replace('±', '$\\pm$').replace('-', '$-$')}}}")
    open(os.path.join(GEN, "numbers.tex"), "w").write("\n".join(lines) + "\n")
    body = re.sub(r"(?<![\w$\\])-(?=\d)", "$-$", "\n".join(tex))  # typographic minus in numbers
    open(os.path.join(GEN, "tables.tex"), "w").write(body + "\n")
    open(os.path.join(GEN, "tables.html"), "w").write("\n".join(html) + "\n")
    json.dump(N, open(os.path.join(GEN, "numbers.json"), "w"), indent=1)
    print(json.dumps(N, indent=1))


if __name__ == "__main__":
    fig_gol_splits()
    fig_delta_forest()
    fig_maze_seeds()
    fig_ttc()
    fig_ablation()
    fig_stability()
    fig_cost()
    fig_horizon()
    fig_h2()
    tables()
