# The nanoLoop benchmark

## Tasks and splits

All data is generated deterministically from a fixed seed and cached under `$NANOLOOP_CACHE` (default `~/.cache/nanoloop`). Every split membership is decided by a SHA-256 hash of the example's defining content, so train and held-out sets are disjoint by construction; `tests/test_tasks.py` checks this.

| Task | Input → output | Train / ID | OOD splits |
|---|---|---|---|
| `arithmetic` | RPN expression of 3–8 operands (digits 1–9, `+ − × ÷` with exact division), operators hidden as `?` → its value | 80% of operand multisets, values 0–101; `id` = held-out 20% of multisets, values 0–101 | `ood`: held-out multisets with values 102–201 |
| `gol` | Game of Life grid (B3/S23, dead border) and step count k ≤ 4 → the grid after k steps | 85% of start patterns | `ood_h1/h2/h3/h10`: held-out patterns at k + 1, 2, 3, 10 |
| `maze` | Perfect maze (randomized Kruskal) with start and goal → the shortest path | mazes of size 2–4 | `ood_n5`: size 5 |
| `sudoku` | Puzzle → solution, graded by validity | `easy` tier (36–45 clues) | `ood_hard`, `ood_extreme` |

Known quirk: on Game of Life many random grids die out or freeze within a few steps, so a longer horizon is not always harder; accuracy at `ood_h10` can exceed `ood_h1`. Results are reported per split for that reason.

## Models compared

| Label | What it is |
|---|---|
| Dense-ParamMatched | The same 4-layer block applied once: same parameters, 1/12 of the loop's forward FLOPs (4 of its 48 layer applications) |
| Dense-FLOPMatched | A dense stack of the same width, deep enough (48 layers for the defaults) to match the loop's forward FLOPs per example. It uses pre-norm layers plus a final RMSNorm, because the recipe's post-norm layer stayed at chance loss at 48 layers on arithmetic (that run is kept in `leaderboard/ablations/`). On the GPU it trains with half the physical batch and 2-step gradient accumulation, so the effective batch matches the other rows |
| Loop-Naive | The loop with `update = naive`: same block, schedule, horizon and optimizer, no bounded update, gate, dropout or noise |
| Loop-Stabilized | The full 2609.39967 recipe |

## FLOP accounting

Matmul FLOPs only (one multiply-add = 2 FLOPs), forward as derived in `nanoloop/flops.py`, backward = 2× forward for grad-enabled applications only. `tests/test_flops.py` checks the analytic counts against the model's own layer-application counter and checks that Dense-FLOPMatched is within 5% of the loop.

## Win rule

Three seeds (0, 1, 2) for every headline row. For a comparison A − B, compute the paired per-seed deltas. **WIN** if the mean delta ≥ threshold, all three deltas are positive, and the mean > 2 × std. **LOSS** under the mirror condition. Anything else is "no clear difference". Thresholds: +2.5 points for baselines and Hypothesis 2, +3.0 for Hypothesis 1.

## Stress tests

- Gradient horizon sweep on arithmetic: (K_H, K_L) ∈ {(1,1), (1,3), (2,2), full}, ID vs OOD.
- Physical batch vs. gradient accumulation at equal effective batch on Game of Life, with pre-clip gradient norms logged.
- 64-cycle stability: state norm and relative step per cycle over 64 high-level cycles for trained naive and stabilized loops, and for untrained `accum` vs `stabilized`.

## FLOP tiers for submissions

| Tier | Max training FLOPs per run |
|---|---|
| S | 1e15 |
| M | 1e16 |
| L | 1e17 |

See [leaderboard/README.md](../leaderboard/README.md) for how to submit.
