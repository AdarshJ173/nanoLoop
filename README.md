# nanoLoop

nanoLoop is a minimal, hackable PyTorch lab for tiny (<15M parameter) looped and recursive reasoning models, with a FLOP-normalized speedrun benchmark. Every number it reports comes with its parameter count, training FLOPs and inference FLOPs, and is compared against dense baselines matched on both.

The core model is one file (`nanoloop/model.py`, under 250 lines): a shared 4-layer post-norm Transformer block looped as a two-level recurrence, with the stabilizers from [*Stabilizing Recursive Reasoning*](https://arxiv.org/abs/2609.39967) (bounded update, learned gate, truncated gradient horizon, recurrence-consistent dropout, relative state noise).

## Results

<!-- RESULTS:START -->
_not run yet_

Hypothesis 1 (latent search vs. blind looping): **not run yet**. Hypothesis 2 (deep-to-shallow distillation): **not run yet**. Full tables: [RESULTS.md](RESULTS.md).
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

This section is filled in from the measured results once the GPU runs are done; until then see the results block above, which `nanoloop report` writes. Negative results are reported with the same prominence as positive ones.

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
