# nanoLoop

nanoLoop is a minimal, hackable PyTorch lab for tiny (<15M parameter) looped and recursive reasoning models, with a FLOP-normalized speedrun benchmark. Every number it reports comes with its parameter count, training FLOPs and inference FLOPs, and is compared against dense baselines matched on both.

The core model is one file (`nanoloop/model.py`, under 300 lines): a shared 4-layer post-norm Transformer block looped as a two-level recurrence, with the stabilizers from [*Stabilizing Recursive Reasoning*](https://arxiv.org/abs/2609.39967) (bounded update, learned gate, truncated gradient horizon, recurrence-consistent dropout, relative state noise).

**Paper:** [*nanoLoop: A FLOP-Normalized Lab and Benchmark for Tiny Looped Reasoning Models*](https://adarshj173.github.io/nanoLoop/) ([PDF](paper/nanoloop-paper.pdf), [LaTeX source and figure scripts](paper/)). Every number, chart and table in it is generated from `leaderboard/results/`.

## Results

<!-- RESULTS:START -->
| Task | Split | Model | Model acc | Dense-FLOPMatched | Paired Δ (model − dense) | Seeds | Verdict |
|---|---|---|---|---|---|---|---|
| arithmetic | id | Loop-Naive | 48.4 ± 0.3 | 47.7 ± 1.3 | 0.7 ± 1.2 | 3 | no clear difference |
| arithmetic | ood | Loop-Naive | 2.2 ± 0.4 | 3.3 ± 0.3 | -1.1 ± 0.5 | 3 | no clear difference |
| arithmetic | id | Loop-Stabilized | 44.7 ± 0.4 | 47.7 ± 1.3 | -2.9 ± 1.1 | 3 | LOSS |
| arithmetic | ood | Loop-Stabilized | 2.1 ± 0.1 | 3.3 ± 0.3 | -1.2 ± 0.4 | 3 | no clear difference |
| gol | id | Loop-Naive | 57.6 ± 3.2 | 53.2 ± 0.8 | 4.4 ± 3.3 | 3 | no clear difference |
| gol | ood_h1 | Loop-Naive | 21.6 ± 1.3 | 11.6 ± 0.2 | 10.0 ± 1.5 | 3 | WIN |
| gol | ood_h2 | Loop-Naive | 17.8 ± 3.2 | 12.0 ± 0.1 | 5.8 ± 3.1 | 3 | no clear difference |
| gol | ood_h3 | Loop-Naive | 18.9 ± 0.6 | 11.1 ± 0.2 | 7.8 ± 0.8 | 3 | WIN |
| gol | ood_h10 | Loop-Naive | 3.1 ± 0.0 | 3.6 ± 0.6 | -0.6 ± 0.6 | 3 | no clear difference |
| gol | id | Loop-Stabilized | 49.6 ± 1.7 | 53.2 ± 0.8 | -3.5 ± 1.6 | 3 | LOSS |
| gol | ood_h1 | Loop-Stabilized | 13.6 ± 7.6 | 11.6 ± 0.2 | 2.0 ± 7.6 | 3 | no clear difference |
| gol | ood_h2 | Loop-Stabilized | 12.7 ± 7.9 | 12.0 ± 0.1 | 0.7 ± 7.9 | 3 | no clear difference |
| gol | ood_h3 | Loop-Stabilized | 12.2 ± 4.7 | 11.1 ± 0.2 | 1.1 ± 4.9 | 3 | no clear difference |
| gol | ood_h10 | Loop-Stabilized | 9.2 ± 10.6 | 3.6 ± 0.6 | 5.6 ± 10.6 | 3 | no clear difference |
| gol | id | Loop-DeepSup | 56.8 ± 4.2 | 53.2 ± 0.8 | 3.6 ± 4.3 | 3 | no clear difference |
| gol | ood_h1 | Loop-DeepSup | 22.1 ± 1.7 | 11.6 ± 0.2 | 10.5 ± 1.9 | 3 | WIN |
| gol | ood_h2 | Loop-DeepSup | 19.5 ± 0.5 | 12.0 ± 0.1 | 7.5 ± 0.4 | 3 | WIN |
| gol | ood_h3 | Loop-DeepSup | 21.7 ± 3.5 | 11.1 ± 0.2 | 10.6 ± 3.7 | 3 | WIN |
| gol | ood_h10 | Loop-DeepSup | 3.1 ± 0.1 | 3.6 ± 0.6 | -0.5 ± 0.6 | 3 | no clear difference |
| maze | id | Loop-Naive | 73.8 ± 37.9 | 99.7 ± 0.2 | -25.9 ± 38.0 | 5 | no clear difference |
| maze | ood_n5 | Loop-Naive | 45.5 ± 26.6 | 37.7 ± 17.2 | 7.8 ± 29.7 | 5 | no clear difference |
| maze | id | Loop-Stabilized | 94.7 ± 4.1 | 99.7 ± 0.2 | -5.1 ± 4.3 | 5 | no clear difference |
| maze | ood_n5 | Loop-Stabilized | 49.9 ± 6.4 | 37.7 ± 17.2 | 12.2 ± 21.0 | 5 | no clear difference |
| maze | id | Loop-DeepSup | 70.1 ± 49.4 | 99.7 ± 0.2 | -29.6 ± 49.5 | 3 | no clear difference |
| maze | ood_n5 | Loop-DeepSup | 43.6 ± 27.1 | 37.7 ± 17.2 | 10.3 ± 22.0 | 3 | no clear difference |

Hypothesis 1 (latent search vs. blind looping): **weak / mixed (search beats blind looping or stopping at 1×, never both)**. Hypothesis 2 (deep-to-shallow distillation): **not supported**. Full tables: [RESULTS.md](RESULTS.md).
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
python experiments/run_speedrun.py --phase 3   # v0.2: stabilizer ablation, extra maze seeds, deep supervision
nanoloop report                                # regenerate RESULTS.md, this README's table and the figures
```

Other commands: `nanoloop eval runs/<name>.pt`, `nanoloop sweep-ttc runs/<name>.pt`, `nanoloop verify-submission <file.json>`.

## What is in the box

| Path | What it is |
|---|---|
| `nanoloop/model.py` | Dense and looped models; `naive`, `accum` and `stabilized` update rules (stabilizers can be switched on one at a time); truncated horizon; consistent dropout; optional random-depth deep supervision |
| `nanoloop/tasks/` | Arithmetic (RPN, held-out multisets + OOD values 102–201), Game of Life (unseen grids + longer horizons), Maze (larger mazes), Sudoku (harder tiers) |
| `nanoloop/flops.py` | Analytic FLOP counter, checked against the model's own layer-application counter in tests |
| `nanoloop/search.py` | Test-time compute strategies at matched inference FLOPs: blind looping, answer/latent resampling, contraction-gated halting, perturbation self-consistency |
| `nanoloop/distill.py` | Deep-to-shallow latent self-distillation (EMA teacher run 2× deeper) |
| `experiments/` | `run_speedrun.py` (both phases, resumable, one JSON per job), `gpu_boot.sh` (CUDA check + idle/max-hours self-destruct), `run_cpu_smoke.sh` |
| `leaderboard/` | Submission schema, results JSON, `nanoloop verify-submission` |
| `examples/custom_loop_cell.py` | 25-line template for plugging in your own update rule |

## What worked and what didn't

Every row below comes from `RESULTS.md` (paired per-seed deltas against the 48-layer FLOP-matched dense model, 3 seeds, 5 on mazes, and the win rule in "Rules of the benchmark"). v0.2 added Loop-Naive and Loop-DeepSup as headline models, two more maze seeds, a one-at-a-time stabilizer ablation and a corrected test-time compute (H1) verdict. The negatives are still most of the result.

**Worked**

- **Plain looping beats the dense model out of distribution on Game of Life.** Loop-Naive wins one step past the training horizon (+10.0 ± 1.5) and three steps past it (+7.8 ± 0.8) with 12× fewer parameters. In-distribution (+4.4 ± 3.3) and two steps past (+5.8 ± 3.1) do not pass the rule, and ten steps past is chance for every model.
- **Random-depth deep supervision is the strongest loop model on Game of Life.** Loop-DeepSup (training depth drawn from 2 to 6 H-cycles per batch, same expected FLOPs) wins on three OOD splits: +10.5 ± 1.9, +7.5 ± 0.4 and +10.6 ± 3.7. It stays finite over 64 cycles, though Game of Life accuracy drifts from 60.4% at 4 cycles to 52.1% at 64.
- **Calibrated contraction halting saves compute.** With the threshold set from data (the median step size) it matches blind looping within about a point while spending 2.6–5.9× instead of 8× (mean over seeds at the 8× budget; the maze OOD split spends the most). In v0.1 the threshold was fixed at 0.01, which never fired, so contraction looked identical to blind looping.
- **Every model stays finite over 64 cycles**, and the bounded update keeps the state norm flat (untrained accumulation grows about 60×).
- **Full backpropagation through the recurrence gave the best OOD score** in the horizon sweep (5.8 vs 1.5–2.0 for truncated horizons, one seed).

**Didn't work**

- **Mazes are no clear difference after five seeds.** The v0.1 Loop-Stabilized maze gap (+18.4 over 3 seeds) shrinks to +12.2 ± 21.0 over 5, because the dense model happens to score 63.2% on seed 3. Loop-Naive is +7.8 ± 29.7 and Loop-DeepSup +10.3 ± 22.0.
- **Plain looping is fragile on mazes.** Loop-Naive collapsed on maze seed 2 (9.3% in-distribution) and Loop-DeepSup on seed 1 (13.0%). Loop-Stabilized was the only loop model with no collapse in 5 seeds (88.5–97.6% in-distribution). That robustness is the one thing the stabilizers bought.
- **No single stabilizer helps on Game of Life.** Adding each one alone to Loop-Naive (seed 0) changes the mean over the five splits by −0.4 to −1.4 points, and consistent dropout costs 15 points in-distribution. All four together (Loop-Stabilized) cost 6.7 points and lose in-distribution to the dense model on Game of Life (−3.5) and arithmetic (−2.9).
- **Arithmetic is no clear difference for Loop-Naive** (+0.7 in-distribution, −1.1 OOD), and both loop models collapse when looped past their training depth (Loop-Naive 48.9% at 4 cycles, 24.3% at 8).
- **Test-time search (H1) is weak and mixed.** 3 of 252 search-vs-blind comparisons pass, all on Loop-Stabilized where extra blind looping hurts. Separately, 5 search settings on maze Loop-Stabilized beat stopping at 1× (best: resampling z at 8×, +10.8 ± 4.2), but none of them beats blind looping. No setting does both, and Loop-Naive and Loop-DeepSup show no search wins at all. The v0.1 README said nothing beats stopping at 1×; that was a reporting bug that only checked the blind-loop winners.
- **Deep-to-shallow self-distillation (H2) is a clean negative.** With the same extra FLOPs, plain training wins in-distribution on every seed (−24 to −47 points on arithmetic). In v0.2 it was not rerun on Game of Life: running Loop-DeepSup twice as deep is 1.3 points worse than 1× on average, so a 2T teacher has nothing to teach.
- **A post-norm 48-layer dense baseline barely trains** (5.2% vs about 47% for pre-norm). It is kept in `leaderboard/ablations/` and replaced by pre-norm with a final RMSNorm.

**Cost and caveats**

- v0.1 took 3.09 GPU-hours on two RTX 4090s ($2.75). v0.2 took about 1.5 hours on one Secure Cloud RTX 4090 (about $1.30). Heavy arithmetic was not run.
- Stability, ablation and the 64-cycle numbers are seed 0 only. v0.2 test-time compute sweeps evaluate 500 examples per split (v0.1 used 1000). The win rule has no correction for multiple comparisons.
- Reruns of Loop-Naive Game of Life seeds 0 and 1 land within 1–2 points of the originals; the Loop-Naive maze seed 0 rerun moves OOD from 56.3% to 64.3%, which is how noisy the maze OOD split is.

![Test-time compute on arithmetic](docs/figures/ttc_arithmetic.png)
![Test-time compute on Game of Life](docs/figures/ttc_gol.png)
![Test-time compute on Game of Life, Loop-Naive](docs/figures/ttc_gol_loop_naive.png)
![Test-time compute on Game of Life, Loop-DeepSup](docs/figures/ttc_gol_loop_deepsup.png)
![Test-time compute on mazes](docs/figures/ttc_maze.png)
![Test-time compute on mazes, Loop-Naive](docs/figures/ttc_maze_loop_naive.png)
![Test-time compute on mazes, Loop-DeepSup](docs/figures/ttc_maze_loop_deepsup.png)

## Rules of the benchmark

- Three seeds (0, 1, 2), five on mazes (0–4), mean ± std, paired per-seed deltas.
- A difference counts as a win only if the mean delta is at least +2.5 points (+3.0 for test-time compute), all seeds agree in sign, and the mean is more than twice the standard deviation.
- Every run logs `params`, `train_flops`, `inference_flops_per_sample`, `wall_sec`, `physical_batch_size` and `effective_batch_size`.
- Out-of-distribution splits are disjoint from training by construction and checked by hash in the tests.

Details: [docs/BENCHMARK.md](docs/BENCHMARK.md). Equations and the deviations from the papers: [docs/THEORY.md](docs/THEORY.md).

## Citing

See [CITATION.cff](CITATION.cff). nanoLoop builds directly on HRM (arXiv 2506.21734), TRM (2510.04871), URM (2512.14693) and 2609.39967; please cite them too.

## License

MIT
