"""Regenerate RESULTS.md, the README results block and docs/figures/*.png from leaderboard/results/*.json."""
import glob
import os
import re
import statistics as st
from collections import defaultdict

from .presets import LABELS, VARIANTS
from .report import ROOT, fmt_flops, load_results, ms, verdict

FIG = os.path.join(ROOT, "docs", "figures")
H1_THRESHOLD, H2_THRESHOLD = 3.0, 2.5
PRIMARY = {"arithmetic": ["ood"], "gol": ["ood_h1", "ood_h2", "ood_h3", "ood_h10"], "maze": ["ood_n5"],
           "sudoku": ["ood_hard"]}


def core_tables():
    rows = load_results("train", experiment="core")
    by = defaultdict(list)
    for r in rows:
        by[(r["task"], r["tags"]["variant"])].append(r)
    out, headline = [], []
    for task in sorted({t for t, _ in by}):
        splits = list(next(r for (t, _), rs in by.items() if t == task for r in rs)["metrics"])
        out.append(f"\n### {task}\n")
        out.append("| Model | Params | Fwd FLOPs/ex | Train FLOPs | Seeds | " + " | ".join(splits) + " |")
        out.append("|---" * (5 + len(splits)) + "|")
        for v in VARIANTS:
            rs = by.get((task, v))
            if not rs:
                continue
            line = (f"| {LABELS[v]} | {rs[0]['params'] / 1e6:.2f}M | {fmt_flops(rs[0]['inference_flops_per_sample'])}"
                    f" | {fmt_flops(st.mean(r['train_flops'] for r in rs))} | {len(rs)} | "
                    + " | ".join(ms(r["metrics"][s] for r in rs) for s in splits) + " |")
            out.append(line)
            if v in ("dense_flop", "loop_stab"):
                headline.append((task, v, rs, splits))
    return "\n".join(out) or "_not run yet_", headline


def paired(a_runs, b_runs, split):
    a = {r["seed"]: r["metrics"][split] for r in a_runs}
    b = {r["seed"]: r["metrics"][split] for r in b_runs}
    return [a[s] - b[s] for s in sorted(set(a) & set(b))]


def headline_table(headline):
    by = defaultdict(dict)
    for task, v, rs, splits in headline:
        by[task][v] = (rs, splits)
    lines = ["| Task | Split | Dense-FLOPMatched | Loop-Stabilized | Paired Δ (loop − dense) | Verdict |",
             "|---|---|---|---|---|---|"]
    for task, d in by.items():
        if len(d) < 2:
            continue
        (dr, splits), (lr, _) = d["dense_flop"], d["loop_stab"]
        for s in splits:
            dl = paired(lr, dr, s)
            lines.append(f"| {task} | {s} | {ms(r['metrics'][s] for r in dr)} | {ms(r['metrics'][s] for r in lr)}"
                         f" | {ms(dl)} | {verdict(dl, 2.5)} |")
    return "\n".join(lines) if len(lines) > 2 else "_not run yet_"


def flop_parity():
    rows = load_results("train", experiment="core")
    seen, lines = set(), ["| Task | Model | Layer applications / ex | Fwd FLOPs/ex | ratio to Loop-Stabilized |",
                          "|---|---|---|---|---|"]
    ref = {r["task"]: r["inference_flops_per_sample"] for r in rows if r["tags"]["variant"] == "loop_stab"}
    for r in sorted(rows, key=lambda r: (r["task"], VARIANTS.index(r["tags"]["variant"]))):
        key = (r["task"], r["tags"]["variant"])
        if key in seen or r["task"] not in ref:
            continue
        seen.add(key)
        mc = r["model_config"]
        apps = mc["n_layers"] if mc["arch"] == "dense" else mc.get("act_steps", 1) * mc["h_cycles"] * (mc["l_cycles"] + 1) * mc["n_layers"]
        lines.append(f"| {r['task']} | {LABELS[key[1]]} | {apps} | {fmt_flops(r['inference_flops_per_sample'])} | "
                     f"{r['inference_flops_per_sample'] / ref[r['task']]:.3f} |")
    return "\n".join(lines) if len(lines) > 2 else "_not run yet_"


def horizon_table():
    rows = load_results("train", experiment="horizon")
    core = [r for r in load_results("train", experiment="core", variant="loop_stab", task="arithmetic")
            if r["seed"] == 0]
    lines = ["| (K_L, K_H) | Train FLOPs | ID | OOD |", "|---|---|---|---|"]
    items = [((r["tags"]["k_l"], r["tags"]["k_h"]), r) for r in rows] + [((2, 2), r) for r in core]
    for (kl, kh), r in sorted(items, key=lambda x: (x[0][0] or 9, x[0][1] or 9)):
        name = "full" if kl == 0 else f"({kl}, {kh})"
        lines.append(f"| {name} | {fmt_flops(r['train_flops'])} | {r['metrics']['id']:.1f} | {r['metrics']['ood']:.1f} |")
    return "\n".join(lines) if len(lines) > 2 else "_not run yet_"


def batch_table():
    rows = load_results("train", experiment="batch")
    core = [r for r in load_results("train", experiment="core", variant="loop_stab", task="gol") if r["seed"] == 0]
    lines = ["| Physical batch | Accum steps | Effective batch | Mean pre-clip grad norm | " +
             " | ".join(core[0]["metrics"]) + " |" if core else "", ""]
    if not core:
        return "_not run yet_"
    lines[1] = "|---" * (4 + len(core[0]["metrics"])) + "|"
    for r in core + rows:
        lines.append(f"| {r['physical_batch_size']} | {r['effective_batch_size'] // r['physical_batch_size']} | "
                     f"{r['effective_batch_size']} | {r['grad_norm_preclip_mean']:.3f} | "
                     + " | ".join(f"{r['metrics'][s]:.1f}" for s in core[0]["metrics"]) + " |")
    return "\n".join(lines)


def stability_section():
    out = []
    for r in load_results("stability"):
        task = r["tags"]["task"]
        out.append(f"\n**{task}** (64 recurrent H-cycles, 256 ID inputs)\n")
        out.append("| Model | finite | ‖z_H‖ at cycle 1 / 64 | ‖Δz_H‖/‖z_H‖ at cycle 1 / 64 | acc @ 4/8/16/32/64 cycles |")
        out.append("|---|---|---|---|---|")
        for name, t in r["runs"].items():
            acc = t.get("acc_vs_steps")
            accs = " / ".join(f"{list(v.values())[0]:.1f}" for v in acc.values()) if acc else "–"
            out.append(f"| {name} | {t['finite']} | {t['norm'][0]:.3g} / {t['norm'][-1]:.3g} | "
                       f"{t['rel_step'][0]:.3g} / {t['rel_step'][-1]:.3g} | {accs} |")
    return "\n".join(out) or "_not run yet_"


def h1_section(plots=True):
    res = load_results("ttc")
    by = defaultdict(lambda: defaultdict(dict))  # task -> (split, method, mult) -> seed -> acc
    flops = defaultdict(list)
    for r in res:
        for row in r["rows"]:
            by[r["tags"]["task"]][(row["split"], row["method"], row["mult"])][r["tags"]["seed"]] = row["acc"]
            flops[(r["tags"]["task"], row["split"], row["method"], row["mult"])].append(row["flops_ratio"])
    out, verdicts = [], []
    for task, d in by.items():
        splits = sorted({k[0] for k in d}, key=lambda s: (s != "id", s))
        methods = sorted({k[1] for k in d}, key=lambda m: (m != "blind", m))
        mults = sorted({k[2] for k in d})
        for split in splits:
            out.append(f"\n**{task} / {split}** — accuracy (mean ± std over seeds) at matched inference FLOPs; "
                       "Δ = paired delta vs. blind looping at the same budget\n")
            out.append("| Method | " + " | ".join(f"{m}× FLOPs" for m in mults) + " |")
            out.append("|---" * (1 + len(mults)) + "|")
            for meth in methods:
                cells = []
                for m in mults:
                    acc = d[(split, meth, m)]
                    cell = ms(acc.values())
                    if meth != "blind":
                        bl = d[(split, "blind", m)]
                        dl = [acc[s] - bl[s] for s in sorted(set(acc) & set(bl))]
                        v = verdict(dl, H1_THRESHOLD)
                        cell += f" (Δ {ms(dl)}{', **' + v + '**' if v in ('WIN', 'LOSS') else ''})"
                        if m > 1 and split in PRIMARY.get(task, []):
                            b1 = d[(split, "blind", 1)] if 1 in mults else {}
                            d1 = [acc[s] - b1[s] for s in sorted(set(acc) & set(b1))]
                            verdicts.append((task, split, meth, m, dl, v, d1))
                    fr = flops[(task, split, meth, m)]
                    if meth == "contraction" and fr:
                        cell += f" [{st.mean(fr):.2f}×]"
                    cells.append(cell)
                out.append(f"| {meth} | " + " | ".join(cells) + " |")
        if plots:
            _plot_ttc(task, d, flops, splits, methods, mults)
    return "\n".join(out) or "_not run yet_", verdicts


def _plot_ttc(task, d, flops, splits, methods, mults):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ood = [s for s in splits if s.startswith("ood")] or splits
    fig, axes = plt.subplots(1, len(ood), figsize=(4 * len(ood), 3.2), squeeze=False)
    for ax, split in zip(axes[0], ood):
        for meth in methods:
            xs = [st.mean(flops[(task, split, meth, m)]) for m in mults]
            ys = [st.mean(d[(split, meth, m)].values()) for m in mults]
            ax.plot(xs, ys, marker="o", label=meth)
        ax.set_xscale("log", base=2)
        ax.set_title(f"{task} / {split}")
        ax.set_xlabel("inference FLOPs (× base pass)")
        ax.set_ylabel("exact accuracy (%)")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, f"ttc_{task}.png"), dpi=120)
    plt.close(fig)


def h2_section():
    rows = load_results("train", experiment="h2")
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by[r["task"]][r["tags"]["arm"]][r["seed"]] = r
    out, verdicts = [], []
    for task, arms in by.items():
        if "distill" not in arms or "extra" not in arms:
            continue
        seeds = sorted(set(arms["distill"]) & set(arms["extra"]))
        splits = list(arms["distill"][seeds[0]]["metrics"])
        out.append(f"\n**{task}** — both arms continue the same Phase-1 Loop-Stabilized checkpoint with identical "
                   "extra training FLOPs (teacher passes included)\n")
        out.append("| Seed | Extra FLOPs distill / standard | " + " | ".join(
            f"{s}: distill / standard / Δ" for s in splits) + " |")
        out.append("|---" * (2 + len(splits)) + "|")
        for s in seeds:
            a, b = arms["distill"][s], arms["extra"][s]
            out.append(f"| {s} | {fmt_flops(a['train_flops_this_run'])} / {fmt_flops(b['train_flops_this_run'])} | "
                       + " | ".join(f"{a['metrics'][k]:.1f} / {b['metrics'][k]:.1f} / {a['metrics'][k] - b['metrics'][k]:+.1f}"
                                    for k in splits) + " |")
        for k in splits:
            if k.startswith("ood"):
                dl = [arms["distill"][s]["metrics"][k] - arms["extra"][s]["metrics"][k] for s in seeds]
                verdicts.append((task, k, dl, verdict(dl, H2_THRESHOLD)))
    return "\n".join(out) or "_not run yet_", verdicts


def ablation_section():
    """Runs kept out of the main tables on purpose (failed designs we replaced), from leaderboard/ablations/."""
    import glob
    import json
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "leaderboard", "ablations", "*.json"))):
        r = json.load(open(p))
        note = r.get("note", "")
        m = ", ".join(f"{k} {v:.1f}" for k, v in r.get("metrics", {}).items())
        out.append(f"- `{os.path.basename(p)}` ({r.get('params', 0) / 1e6:.1f}M params): {m}. {note}".rstrip())
    return "\n".join(out) or "_none_"


def gpu_accounting():
    rows = load_results("train")
    secs = sum(r["wall_sec"] for r in rows if r.get("device", "cpu") != "cpu")
    return secs


def main():
    core, headline = core_tables()
    h1, v1 = h1_section()
    h2, v2 = h2_section()
    h1_lines = "\n".join(f"- {t} / {s} / {m} at {x}×: Δ {ms(dl)} → **{v}**" for t, s, m, x, dl, v, _ in v1) or "- not run"
    wins1 = [w for w in v1 if w[5] == "WIN"]
    h1_vs1 = "\n".join(
        f"- {t} / {s} / {m} at {x}×: Δ vs. the 1× model {ms(d1)} → **{verdict(d1, H1_THRESHOLD)}**"
        for t, s, m, x, dl, v, d1 in wins1)
    if wins1:
        h1_vs1 = (f"{len(wins1)} of {len(v1)} comparisons pass the rule. Blind looping loses accuracy past 1×, so the "
                  "same strategies are also compared with simply stopping at 1× (no extra compute):\n" + h1_vs1)
    h2_lines = "\n".join(f"- {t} / {s}: Δ {ms(dl)} → **{v}**" for t, s, dl, v in v2) or "- not run"
    h1_win = any(w[5] == "WIN" for w in v1)
    h2_win = any(v == "WIN" for *_, v in v2)
    hl = headline_table(headline)
    beats_1x = any(verdict(w[6], H1_THRESHOLD) == "WIN" for w in wins1)
    h1_txt = ("not run yet" if not v1 else
              "NOT SUPPORTED — no strategy beats blind extra looping under the win rule" if not h1_win else
              f"SUPPORTED against blind looping ({len(wins1)} of {len(v1)} comparisons pass), and a strategy also "
              "beats stopping at 1×" if beats_1x else
              f"SUPPORTED only against blind looping ({len(wins1)} of {len(v1)} comparisons pass, with no correction "
              "for multiple comparisons). No strategy beats simply stopping at 1× under the same rule, so the gain "
              "comes from avoiding the damage that blind extra looping does, not from finding better answers")
    h2_txt = ("not run yet" if not v2 else "SUPPORTED" if h2_win
              else "NOT SUPPORTED — spending the same FLOPs on standard training ties or beats self-distillation")
    figs = "\n".join(f"![TTC {os.path.basename(f)[4:-4]}](docs/figures/{os.path.basename(f)})"
                     for f in sorted(glob.glob(os.path.join(FIG, "ttc_*.png")))) if v1 else ""
    h1_short = "not run yet" if not v1 else ("not supported" if not h1_win else
                                             "supported" if beats_1x else "supported vs. blind looping only")
    h2_short = "not run yet" if not v2 else ("supported" if h2_win else "not supported")
    body = f"""# nanoLoop results

_Auto-generated by `nanoloop report` from `leaderboard/results/*.json`. Do not edit by hand._

Win rule for every comparison: paired per-seed delta over seeds 0, 1, 2; **WIN** only if mean Δ ≥ threshold,
all three deltas have the same (positive) sign and mean Δ > 2× std. Thresholds: +2.5 pts (baselines, H2),
+3.0 pts (H1). Everything else is reported as "no clear difference" (or LOSS if the mirror condition holds).
Training compute on GPU summed over all logged runs: {gpu_accounting() / 3600:.2f} h of train-loop wall time.

## 1. Core table (exact accuracy %, mean ± std over seeds)
{core}

### Headline: Loop-Stabilized vs. Dense-FLOPMatched
{hl}

## 2. FLOP parity breakdown (forward FLOPs per example, matmul only)
{flop_parity()}

## 3. Gradient-horizon sweep (arithmetic, seed 0)
{horizon_table()}

## 4. Physical batch vs. gradient accumulation (Game of Life, seed 0, equal effective batch)
{batch_table()}

## 5. 64-cycle numerical stability
{stability_section()}

## 6. Hypothesis 1 — where to spend test-time compute
{h1}

Pre-registered comparisons on the primary OOD splits (budgets 2×, 4×, 8×; threshold +{H1_THRESHOLD}):
{h1_lines}

{h1_vs1 if v1 else ""}

**H1 verdict: {h1_txt}.**

{figs}

## 7. Hypothesis 2 — deep-to-shallow latent self-distillation kill test
{h2}

OOD verdicts (threshold +{H2_THRESHOLD}):
{h2_lines}

**H2 verdict: {h2_txt}.**

## 8. Replaced designs (negative results kept for the record)
{ablation_section()}

## 9. Reproduce
```bash
pip install -e .
python experiments/run_speedrun.py --phase 1   # core table + ablations (RTX 4090, bf16, torch.compile)
python experiments/run_speedrun.py --phase 2   # TTC showdown + distillation kill test
nanoloop report                                # regenerate this file and the figures
```
"""
    with open(os.path.join(ROOT, "RESULTS.md"), "w") as f:
        f.write(body)
    readme = os.path.join(ROOT, "README.md")
    if os.path.exists(readme):
        txt = open(readme).read()
        block = (f"<!-- RESULTS:START -->\n{hl}\n\nHypothesis 1 (latent search vs. blind looping): "
                 f"**{h1_short}**. Hypothesis 2 (deep-to-shallow distillation): "
                 f"**{h2_short}**. Full tables: [RESULTS.md](RESULTS.md).\n"
                 "<!-- RESULTS:END -->")
        txt = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", lambda _: block, txt, flags=re.S)
        open(readme, "w").write(txt)
    print("wrote RESULTS.md")
