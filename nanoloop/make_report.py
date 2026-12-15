"""Regenerate RESULTS.md, the README results block and docs/figures/*.png from leaderboard/results/*.json."""
import glob
import os
import re
import statistics as st
from collections import defaultdict

from .presets import ABLATIONS, LABELS, VARIANTS
from .report import ROOT, fmt_flops, load_results, ms, verdict

FIG = os.path.join(ROOT, "docs", "figures")
H1_THRESHOLD, H2_THRESHOLD = 3.0, 2.5
HEADLINE = ("loop_naive", "loop_stab", "loop_deepsup")  # each is compared with Dense-FLOPMatched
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
            if v in HEADLINE + ("dense_flop",):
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
    lines = ["| Task | Split | Model | Model acc | Dense-FLOPMatched | Paired Δ (model − dense) | Seeds | Verdict |",
             "|---|---|---|---|---|---|---|---|"]
    for task, d in by.items():
        if "dense_flop" not in d:
            continue
        dr, splits = d["dense_flop"]
        for v in HEADLINE:
            if v not in d:
                continue
            lr = d[v][0]
            for s in splits:
                dl = paired(lr, dr, s)
                lines.append(f"| {task} | {s} | {LABELS[v]} | {ms(r['metrics'][s] for r in lr)} | "
                             f"{ms(r['metrics'][s] for r in dr)} | {ms(dl)} | {len(dl)} | {verdict(dl, 2.5)} |")
    return "\n".join(lines) if len(lines) > 2 else "_not run yet_"


def flop_parity():
    rows = load_results("train", experiment="core")
    seen = set()
    lines = ["| Task | Model | Layer applications / ex | Fwd FLOPs/ex | ratio to Loop-Stabilized | "
             "Measured train layer apps / ex (fwd, grad) vs. expected |", "|---|---|---|---|---|---|"]
    ref = {r["task"]: r["inference_flops_per_sample"] for r in rows if r["tags"]["variant"] == "loop_stab"}
    for r in sorted(rows, key=lambda r: (r["task"], VARIANTS.index(r["tags"]["variant"]))):
        key = (r["task"], r["tags"]["variant"])
        if key in seen or r["task"] not in ref:
            continue
        seen.add(key)
        mc = r["model_config"]
        apps = mc["n_layers"] if mc["arch"] == "dense" else mc.get("act_steps", 1) * mc["h_cycles"] * (mc["l_cycles"] + 1) * mc["n_layers"]
        mcomp = [x["measured_compute"] for x in rows if (x["task"], x["tags"]["variant"]) == key and "measured_compute" in x]
        meas = "–" if not mcomp else (
            f"{st.mean(m['layer_apps_fwd_per_ex'] for m in mcomp):.2f}, {st.mean(m['layer_apps_grad_per_ex'] for m in mcomp):.0f}"
            f" vs. {mcomp[0]['expected_layer_apps_fwd_per_ex']:.2f}, {mcomp[0]['expected_layer_apps_grad_per_ex']:.0f}")
        lines.append(f"| {r['task']} | {LABELS[key[1]]} | {apps} | {fmt_flops(r['inference_flops_per_sample'])} | "
                     f"{r['inference_flops_per_sample'] / ref[r['task']]:.3f} | {meas} |")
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


def stab_ablation_table():
    """GoL seed 0: Loop-Naive, Loop-Naive plus one stabilizer, and the full Loop-Stabilized recipe."""
    rows = {r["tags"]["variant"]: r for r in load_results("train", experiment="stab_ablation")}
    core = load_results("train", experiment="core", task="gol")
    for v in ("loop_naive", "loop_stab"):
        rows.update({v: r for r in core if r["tags"]["variant"] == v and r["seed"] == 0})
    order = [v for v in ("loop_naive",) + ABLATIONS + ("loop_stab",) if v in rows]
    if len(order) < 3:
        return "_not run yet_"
    splits = list(rows["loop_naive"]["metrics"])
    lines = ["| Model | " + " | ".join(splits) + " | Δ vs. Loop-Naive (mean over splits) |",
             "|---" * (2 + len(splits)) + "|"]
    base = rows["loop_naive"]["metrics"]
    for v in order:
        m = rows[v]["metrics"]
        dl = st.mean(m[k] - base[k] for k in splits)
        lines.append(f"| {LABELS[v]} | " + " | ".join(f"{m[k]:.1f}" for k in splits) + f" | {dl:+.1f} |")
    return "\n".join(lines) + "\n\nOne seed only, so differences under ~5 points are within seed noise (Loop-Naive's ID std over 3 seeds is ~3 pts)."


def stability_section():
    rows = defaultdict(list)
    for r in load_results("stability"):
        for name, t in r["runs"].items():
            acc = t.get("acc_vs_steps")
            accs = " / ".join(f"{list(v.values())[0]:.1f}" for v in acc.values()) if acc else "–"
            rows[r["tags"]["task"]].append(
                (name.startswith("untrained"), name, f"| {name} | {t['finite']} | {t['norm'][0]:.3g} / {t['norm'][-1]:.3g} | "
                 f"{t['rel_step'][0]:.3g} / {t['rel_step'][-1]:.3g} | {accs} |"))
    out = []
    for task in sorted(rows):
        out.append(f"\n**{task}** (64 recurrent H-cycles, 256 ID inputs)\n")
        out.append("| Model | finite | ‖z_H‖ at cycle 1 / 64 | ‖Δz_H‖/‖z_H‖ at cycle 1 / 64 | acc @ 4/8/16/32/64 cycles |")
        out.append("|---|---|---|---|---|")
        out += [line for *_, line in sorted(rows[task], key=lambda x: (x[0], x[1]))]
    return "\n".join(out) or "_not run yet_"


def h1_section(plots=True):
    res = load_results("ttc")
    by = defaultdict(lambda: defaultdict(dict))  # (task, variant) -> (split, method, mult) -> seed -> acc
    flops, halts = defaultdict(list), defaultdict(list)
    for r in res:
        key = (r["tags"]["task"], r["tags"].get("variant", "loop_stab"))
        for row in r["rows"]:
            by[key][(row["split"], row["method"], row["mult"])][r["tags"]["seed"]] = row["acc"]
            flops[key + (row["split"], row["method"], row["mult"])].append(row["flops_ratio"])
            if "halt_frac" in row:
                halts[key + (row["split"], row["method"], row["mult"])].append(row["halt_frac"])
    out, verdicts = [], []
    for (task, var), d in sorted(by.items(), key=lambda kv: (kv[0][0], HEADLINE.index(kv[0][1]))):
        splits = sorted({k[0] for k in d}, key=lambda s: (s != "id", s))
        methods = sorted({k[1] for k in d}, key=lambda m: (m != "blind", m))
        mults = sorted({k[2] for k in d})
        out.append(f"\n#### {task} — {LABELS[var]}\n")
        for split in splits:
            out.append(f"\n**{task} / {LABELS[var]} / {split}** — accuracy (mean ± std over seeds) at matched "
                       "inference FLOPs; Δ = paired delta vs. blind looping at the same budget; contraction cells "
                       "show [FLOPs spent × base, share of examples that halted early]\n")
            out.append("| Method | " + " | ".join(f"{m}× FLOPs" for m in mults) + " |")
            out.append("|---" * (1 + len(mults)) + "|")
            for meth in methods:
                cells = []
                for m in mults:
                    acc = d[(split, meth, m)]
                    cell = ms(acc.values())
                    b1 = d[(split, "blind", 1)] if 1 in mults else {}
                    d1 = [acc[s] - b1[s] for s in sorted(set(acc) & set(b1))]
                    if meth != "blind":
                        bl = d[(split, "blind", m)]
                        dl = [acc[s] - bl[s] for s in sorted(set(acc) & set(bl))]
                        v = verdict(dl, H1_THRESHOLD)
                        cell += f" (Δ {ms(dl)}{', **' + v + '**' if v in ('WIN', 'LOSS') else ''})"
                    else:
                        dl, v = d1, verdict(d1, H1_THRESHOLD)
                    if m > 1 and split in PRIMARY.get(task, []):
                        verdicts.append((task, var, split, meth, m, dl, v, d1))
                    k = (task, var, split, meth, m)
                    if meth.startswith("contraction") and flops[k]:
                        hf = f", {100 * st.mean(halts[k]):.0f}% halted" if halts[k] else ""
                        cell += f" [{st.mean(flops[k]):.2f}×{hf}]"
                    cells.append(cell)
                out.append(f"| {meth} | " + " | ".join(cells) + " |")
        if plots:
            _plot_ttc(task, var, d, flops, splits, methods, mults)
    return "\n".join(out) or "_not run yet_", verdicts


def _plot_ttc(task, var, d, flops, splits, methods, mults):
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
            xs = [st.mean(flops[(task, var, split, meth, m)]) for m in mults]
            ys = [st.mean(d[(split, meth, m)].values()) for m in mults]
            ax.plot(xs, ys, marker="o", label=meth)
        ax.set_xscale("log", base=2)
        ax.set_title(f"{task} / {LABELS[var]} / {split}", fontsize=9)
        ax.set_xlabel("inference FLOPs (× base pass)")
        ax.set_ylabel("exact accuracy (%)")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, f"ttc_{task}{'' if var == 'loop_stab' else '_' + var}.png"), dpi=120)
    plt.close(fig)


def h2_section():
    rows = load_results("train", experiment="h2")
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by[(r["task"], r["tags"].get("variant", "loop_stab"))][r["tags"]["arm"]][r["seed"]] = r
    out, verdicts = [], []
    for (task, var), arms in by.items():
        if "distill" not in arms or "extra" not in arms:
            continue
        seeds = sorted(set(arms["distill"]) & set(arms["extra"]))
        splits = list(arms["distill"][seeds[0]]["metrics"])
        out.append(f"\n**{task} / {LABELS[var]}** — both arms continue the same Phase-1 checkpoint with identical "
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
                verdicts.append((task, var, k, dl, verdict(dl, H2_THRESHOLD)))
    for g in load_results("gate"):
        t, v = g["tags"]["task"], g["tags"]["variant"]
        out.append(f"\nGate for H2 on {t} / {LABELS[v]}: running it twice as deep (2T) vs. 1T changes accuracy by "
                   f"{g['mean']:+.1f} pts on average over seeds 0-2 and all splits, so H2 was "
                   f"{'run' if g['run_h2'] else 'skipped (a deeper teacher is worse than the student)'}.")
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
    h1_lines = "\n".join(
        f"- {t} / {LABELS[var]} / {s} / {m} at {x}×: Δ {ms(dl)} vs. {'1×' if m == 'blind' else 'blind'} → **{v}**"
        for t, var, s, m, x, dl, v, _ in v1) or "- not run"
    wins1 = [w for w in v1 if w[3] != "blind" and w[6] == "WIN"]
    beat1 = [w for w in v1 if verdict(w[7], H1_THRESHOLD) == "WIN"]
    h1_vs1 = "\n".join(f"- {t} / {LABELS[var]} / {s} / {m} at {x}×: Δ vs. 1× {ms(d1)} → **WIN**"
                        for t, var, s, m, x, dl, v, d1 in beat1)
    h1_vs1 = ("Comparisons that beat simply stopping at 1× (no extra compute):\n" + h1_vs1) if beat1 else (
        "No method, blind deeper looping included, beats simply stopping at 1× under the win rule." if v1 else "")
    h2_lines = "\n".join(f"- {t} / {LABELS[var]} / {s}: Δ {ms(dl)} → **{v}**" for t, var, s, dl, v in v2) or "- not run"
    h2_win = any(v == "WIN" for *_, v in v2)
    hl = headline_table(headline)
    n_cmp = sum(1 for w in v1 if w[3] != "blind")
    both = [w for w in wins1 if w in beat1]
    where = lambda ws: ", ".join(sorted({f"{t} / {LABELS[var]}" for t, var, *_ in ws}))
    if not v1:
        h1_txt = "not run yet"
    elif both:
        h1_txt = (f"SUPPORTED: {len(both)} search settings beat both blind extra looping and stopping at 1× "
                  f"({where(both)})")
    elif wins1 or beat1:
        h1_txt = (f"WEAK / MIXED: {len(wins1)} of {n_cmp} search-vs-blind comparisons pass"
                  + (f" (all on {where(wins1)}, where blind extra looping collapses)" if wins1 else "")
                  + f", and {len(beat1)} search settings beat stopping at 1×"
                  + (f" ({where(beat1)})" if beat1 else "")
                  + ", but no setting does both under the win rule (no correction for multiple comparisons)")
    else:
        h1_txt = "NOT SUPPORTED: no search strategy beats blind extra looping or stopping at 1× under the win rule"
    h2_txt = ("not run yet" if not v2 else "SUPPORTED" if h2_win
              else "NOT SUPPORTED — spending the same FLOPs on standard training ties or beats self-distillation")
    figs = "\n".join(f"![TTC {os.path.basename(f)[4:-4]}](docs/figures/{os.path.basename(f)})"
                     for f in sorted(glob.glob(os.path.join(FIG, "ttc_*.png")))) if v1 else ""
    h1_short = ("not run yet" if not v1 else "supported" if both else
                "weak / mixed (search beats blind looping or stopping at 1×, never both)" if (wins1 or beat1)
                else "not supported")
    h2_short = "not run yet" if not v2 else ("supported" if h2_win else "not supported")
    body = f"""# nanoLoop results

_Auto-generated by `nanoloop report` from `leaderboard/results/*.json`. Do not edit by hand._

Win rule for every comparison: paired per-seed delta over all shared seeds (3, or 5 for maze in v0.2);
**WIN** only if mean Δ ≥ threshold, every delta has the same (positive) sign and mean Δ > 2× std. Thresholds: +2.5 pts (baselines, H2),
+3.0 pts (H1). Everything else is reported as "no clear difference" (or LOSS if the mirror condition holds).
Training compute on GPU summed over all logged runs: {gpu_accounting() / 3600:.2f} h of train-loop wall time.
Loop models use about 67% of Dense-FLOPMatched's training FLOPs (one third fewer) at equal forward FLOPs per example;
the gap is the truncated gradient horizon (see sections 1 and 3).
Test-time compute sweeps (section 6) evaluate 1000 examples per split for the v0.1 Loop-Stabilized runs and 500 per split
for the v0.2 Loop-Naive and Loop-DeepSup runs; core-table accuracies use the full 2000-example splits.

## 1. Core table (exact accuracy %, mean ± std over seeds)
{core}

### Headline: each loop model vs. Dense-FLOPMatched
{hl}

## 2. FLOP parity breakdown (forward FLOPs per example, matmul only)
{flop_parity()}

## 3. Gradient-horizon sweep (arithmetic, seed 0)
{horizon_table()}

## 4. Physical batch vs. gradient accumulation (Game of Life, seed 0, equal effective batch)
{batch_table()}

## 5. 64-cycle numerical stability
{stability_section()}

## 5b. Stabilizer ablation (Game of Life, seed 0): Loop-Naive plus one stabilizer at a time
{stab_ablation_table()}

## 6. Hypothesis 1 — where to spend test-time compute

_Loop-Stabilized sweeps: 1000 examples per split (v0.1). Loop-Naive and Loop-DeepSup sweeps: 500 examples per split (v0.2)._
{h1}

Pre-registered comparisons on the primary OOD splits (budgets 2×, 4×, 8×; threshold +{H1_THRESHOLD}).
Search methods are compared with blind looping at the same budget; blind looping itself is compared with 1×:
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
python experiments/run_speedrun.py --phase 3   # v0.2: 5-seed maze, stabilizer ablation, deep supervision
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
