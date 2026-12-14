# nanoLoop

nanoLoop is a minimal, hackable PyTorch lab for tiny (<15M parameter) looped and recursive reasoning models, with a FLOP-normalized speedrun benchmark. Every number it reports comes with its parameter count, training FLOPs and inference FLOPs, and is compared against dense baselines matched on both.

The core model is one file (`nanoloop/model.py`, under 250 lines): a shared 4-layer post-norm Transformer block looped as a two-level recurrence, with the stabilizers from [*Stabilizing Recursive Reasoning*](https://arxiv.org/abs/2609.39967) (bounded update, learned gate, truncated gradient horizon, recurrence-consistent dropout, relative state noise).

## Results

<!-- RESULTS:START -->
| Task | Split | Dense-FLOPMatched | Loop-Stabilized | Paired Δ (loop − dense) | Verdict |
|---|---|---|---|---|---|
| arithmetic | id | 47.7 ± 1.3 | 44.7 ± 0.4 | -2.9 ± 1.1 | LOSS |
| arithmetic | ood | 3.3 ± 0.3 | 2.1 ± 0.1 | -1.2 ± 0.4 | no clear difference |
| gol | id | 53.2 ± 0.8 | 49.6 ± 1.7 | -3.5 ± 1.6 | LOSS |
| gol | ood_h1 | 11.6 ± 0.2 | 13.6 ± 7.6 | 2.0 ± 7.6 | no clear difference |
| gol | ood_h2 | 12.0 ± 0.1 | 12.7 ± 7.9 | 0.7 ± 7.9 | no clear difference |
| gol | ood_h3 | 11.1 ± 0.2 | 12.2 ± 4.7 | 1.1 ± 4.9 | no clear difference |
| gol | ood_h10 | 3.6 ± 0.6 | 9.2 ± 10.6 | 5.6 ± 10.6 | no clear difference |
| maze | id | 99.7 ± 0.3 | 92.7 ± 4.5 | -7.0 ± 4.8 | no clear difference |
| maze | ood_n5 | 33.3 ± 12.8 | 51.7 ± 5.1 | 18.4 ± 9.4 | no clear difference |

Hypothesis 1 (latent search vs. blind looping): **supported vs. blind looping only**. Hypothesis 2 (deep-to-shallow distillation): **not supported**. Full tables: [RESULTS.md](RESULTS.md).
<!-- RESULTS:END -->

## Quickstart (about a minute on a laptop CPU)

```bash
pip install -e .
nanoloop train --task arithmetic --variant loop_stab --steps 100 --batch 64 \
  --n-train 2000 --n-eval 200 --model '{"d_model":64,"n_layers":2}' --device cpu
```

That trains a toy model just to show the loop end to end; its accuracy will be low. The full benchmark is:

```bash
python experiments/run_speedrun.py --phase 1   # core table + stress ablations
python experiments/run_speedrun.py --phase 2   # test-time compute showdown + distillation kill test
nanoloop report                                # regenerate RESULTS.md, this README's table and the figures
```

Other commands: `nanoloop eval runs/<name>.pt`, `nanoloop sweep-ttc runs/<name>.pt`, `nanoloop verify-submission <file.json>`.

## What is in the box

| Path | What it is |
|---|---|
| `nanoloop/model.py` | Dense and looped models; `naive`, `accum` and `stabilized` update rules; truncated horizon; consistent dropout |
| `nanoloop/tasks/` | Arithmetic (RPN, held-out multisets + OOD values 102–201), Game of Life (unseen grids + longer horizons), Maze (larger mazes), Sudoku (harder tiers) |
| `nanoloop/flops.py` | Analytic FLOP counter, checked against the model's own layer-application counter in tests |
| `nanoloop/search.py` | Test-time compute strategies at matched inference FLOPs: blind looping, answer/latent resampling, contraction-gated halting, perturbation self-consistency |
| `nanoloop/distill.py` | Deep-to-shallow latent self-distillation (EMA teacher run 2× deeper) |
| `experiments/` | `run_speedrun.py` (both phases, resumable, one JSON per job), `gpu_boot.sh` (CUDA check + idle/max-hours self-destruct), `run_cpu_smoke.sh` |
| `leaderboard/` | Submission schema, results JSON, `nanoloop verify-submission` |
| `examples/custom_loop_cell.py` | 25-line template for plugging in your own update rule |

## What worked and what didn't

Every row below comes from `RESULTS.md` (three seeds, paired deltas, the win rule in "Rules of the benchmark"). The negatives are the main result.

**Didn't work**

- **Looping did not beat a dense model with the same inference FLOPs.** Loop-Stabilized loses in-distribution on arithmetic (−2.9) and Game of Life (−3.5) against the 48-layer FLOP-matched dense model, and no out-of-distribution difference passes the rule. It does use 12× fewer parameters for that compute.
- **The one promising sign is mazes, and it is not yet a result.** On larger mazes than it trained on, Loop-Stabilized beats the FLOP-matched dense model on every seed (+24.1, +23.6, +7.7; mean +18.4), but the spread is too wide to pass the rule (it needs the mean above 2× the std, 18.8). More seeds would settle it.
- **The paper's stabilizers hurt here.** Loop-Naive beat Loop-Stabilized on Game of Life (57.6 vs 49.6 in-distribution, 21.6 vs 13.6 one step past the training horizon) and on mazes (one seed), and Loop-Stabilized collapses when looped past its training depth (arithmetic: 43.9% at 4 cycles, 2.8% at 8).
- **Deep-to-shallow self-distillation (H2) is a clean negative.** With the same extra FLOPs, plain training wins in-distribution on every seed (−24 to −47 points on arithmetic), and no OOD split passes the rule. The 2T teacher is itself a collapsed model (see the line above), so the student learns from bad targets.
- **Test-time search (H1) beats blind looping, but not stopping early.** 3 of 72 pre-registered comparisons pass against blind looping at the same FLOPs (best: resampling z on arithmetic OOD at 2×, +4.0). Against simply stopping at 1×, none passes. The gain is avoiding the damage that extra blind loops do.
- **A post-norm 48-layer dense baseline barely trains** (5.2% vs about 47% for pre-norm). It is kept in `leaderboard/ablations/` and replaced by pre-norm with a final RMSNorm.

**Worked**

- **Full backpropagation through the recurrence gave the best OOD score** in the horizon sweep (5.8 vs 1.5–2.0 for truncated horizons, one seed).
- **Every model stays finite over 64 cycles**, and the bounded update keeps the state norm flat (untrained accumulation grows to about 60× its starting norm).
- **EMA with a warmup** (decay min(0.999, (1+n)/(10+n))) fixed EMA weights lagging far behind the raw weights in short runs.
- **Bugs caught on the way:** the first maze preset (sizes 2–3) has only about 14k unique puzzles, so the de-duplicating generator never finished; the preset now trains on sizes 2–4 and tests on 5, with a test that counts spanning trees to keep that from happening again.

The whole v0.1.0 run took 3.09 GPU-hours on two RTX 4090s ($2.75), H2 was run on arithmetic and Game of Life only.

![Test-time compute on arithmetic](docs/figures/ttc_arithmetic.png)
![Test-time compute on Game of Life](docs/figures/ttc_gol.png)
![Test-time compute on mazes](docs/figures/ttc_maze.png)

## Rules of the benchmark

- Three seeds (0, 1, 2), mean ± std, paired per-seed deltas.
- A difference counts as a win only if the mean delta is at least +2.5 points (+3.0 for test-time compute), all three seeds agree in sign, and the mean is more than twice the standard deviation.
- Every run logs `params`, `train_flops`, `inference_flops_per_sample`, `wall_sec`, `physical_batch_size` and `effective_batch_size`.
- Out-of-distribution splits are disjoint from training by construction and checked by hash in the tests.

Details: [docs/BENCHMARK.md](docs/BENCHMARK.md). Equations and the deviations from the papers: [docs/THEORY.md](docs/THEORY.md).

## Citing

See [CITATION.cff](CITATION.cff). nanoLoop builds directly on HRM (arXiv 2506.21734), TRM (2510.04871), URM (2512.14693) and 2609.39967; please cite them too.

## License

MIT
