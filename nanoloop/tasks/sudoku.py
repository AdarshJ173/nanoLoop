"""Seeded deterministic Sudoku generator with difficulty tiers by number of givens.

Solutions are produced from a canonical pattern by random digit relabelling, row/column permutations
within bands/stacks, band/stack permutations and transposition (a uniform-enough sample of the symmetry
orbit, no external data). Puzzles remove cells down to the tier's clue count. Uniqueness is NOT
enforced, so grading is by validity: the completed grid must respect the givens and all Sudoku rules.
Splits: train = `train_tier` puzzles; id = held-out solutions (by hash), same tier; ood_<tier> = held-out
solutions at the other (harder) tiers.
"""
import numpy as np
import torch

from . import Split, Task, sha_bucket, sha_key

BLANK = 1  # digits 1..9 -> tokens 2..10
TIERS = {"easy": (36, 45), "hard": (26, 30), "extreme": (20, 24)}


def random_solution(rng):
    base = np.array([[(3 * (r % 3) + r // 3 + c) % 9 for c in range(9)] for r in range(9)])
    perm = rng.permutation(9)
    rows = np.concatenate([b * 3 + rng.permutation(3) for b in rng.permutation(3)])
    cols = np.concatenate([b * 3 + rng.permutation(3) for b in rng.permutation(3)])
    g = perm[base][rows][:, cols]
    return (g.T if rng.random() < 0.5 else g) + 1


def valid_grid(g):
    """g: (N, 9, 9) int tensor of digits 1..9 -> bool (N,)"""
    target = torch.arange(1, 10)
    rows = (g.sort(dim=2).values == target).all(dim=(1, 2))
    cols = (g.sort(dim=1).values == target[:, None]).all(dim=(1, 2))
    boxes = g.view(-1, 3, 3, 3, 3).transpose(2, 3).reshape(-1, 9, 9)
    box = (boxes.sort(dim=2).values == target).all(dim=(1, 2))
    return rows & cols & box


class Sudoku(Task):
    name = "sudoku"
    vocab_size = 11
    seq_len = 81

    def __init__(self, train_tier="easy", heldout_pct=10):
        super().__init__(train_tier=train_tier, heldout_pct=heldout_pct)
        self.train_tier, self.heldout_pct = train_tier, heldout_pct
        self.eval_splits = ("id",) + tuple(f"ood_{t}" for t in TIERS if t != train_tier)

    def generate(self, n_train, n_eval, seed):
        rng = np.random.default_rng(seed)
        want = {"train": n_train, **{s: n_eval for s in self.eval_splits}}
        buf = {s: ([], [], []) for s in want}
        seen = set()
        while any(len(buf[s][0]) < want[s] for s in want):
            sol = random_solution(rng)
            key = sol.tobytes()
            if key in seen:
                continue
            held = sha_bucket(key) < self.heldout_pct
            todo = [s for s in want if len(buf[s][0]) < want[s] and (s != "train") == held]
            if not todo:
                continue
            s = todo[int(rng.integers(0, len(todo)))]
            seen.add(key)
            tier = self.train_tier if s in ("train", "id") else s[4:]
            lo, hi = TIERS[tier]
            clues = int(rng.integers(lo, hi + 1))
            keep = np.zeros(81, bool)
            keep[rng.choice(81, size=clues, replace=False)] = True
            flat = sol.flatten() + 1
            x = np.where(keep, flat, BLANK)
            y = np.where(keep, -100, flat)
            buf[s][0].append(x), buf[s][1].append(y), buf[s][2].append(sha_key(key))
        return {s: Split(torch.tensor(np.stack(a)), torch.tensor(np.stack(b)), c) for s, (a, b, c) in buf.items()}

    def check(self, x, y, pred):
        grid = torch.where(x == BLANK, pred, x) - 1
        ok_tokens = ((grid >= 1) & (grid <= 9)).all(dim=1)
        return ok_tokens & valid_grid(grid.clamp(1, 9).view(-1, 9, 9))
