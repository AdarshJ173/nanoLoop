"""Conway's Game of Life (B3/S23) with horizon extrapolation (after arXiv 2609.39967).

Input: two step-count digit tokens (k) + an HxW board (H, W uniform in [min_size, grid_max]) placed on a
fixed grid_max x grid_max canvas (cells outside the board are PAD and always dead).
Target: the board after exactly k steps (non-toroidal; outside the board counts as dead).
Splits:
    train        : initial pattern NOT held out, k in [1, k_max]
    id           : held-out initial patterns (15%), k in [1, k_max]
    ood_h{d}     : held-out initial patterns, k = k_max + d for d in {1, 2, 3, 10}
"""
import numpy as np
import torch
import torch.nn.functional as F

from . import Split, Task, sha_bucket, sha_key

PAD, DEAD, ALIVE = 0, 1, 2


def digit(d):
    return 3 + d  # '0'..'9' -> 3..12


def life_steps(board, mask, k):
    """board, mask: (N, G, G) float {0,1}; k: (N,) int steps. Vectorized B3/S23 with dead outside mask."""
    kernel = torch.ones(1, 1, 3, 3)
    kernel[0, 0, 1, 1] = 0
    b = board.clone()
    for t in range(int(k.max())):
        n = F.conv2d(b[:, None], kernel, padding=1)[:, 0]
        nb = (((n == 3) | ((b == 1) & (n == 2))).float()) * mask
        active = (k > t).float()[:, None, None]
        b = active * nb + (1 - active) * b
    return b


class GameOfLife(Task):
    name = "gol"
    vocab_size = 13

    def __init__(self, grid_max=10, min_size=3, k_max=4, p_alive=0.4, heldout_pct=15):
        super().__init__(grid_max=grid_max, min_size=min_size, k_max=k_max, p_alive=p_alive,
                         heldout_pct=heldout_pct)
        self.G, self.min_size, self.k_max, self.p, self.heldout_pct = grid_max, min_size, k_max, p_alive, heldout_pct
        self.seq_len = 2 + grid_max * grid_max
        self.horizons = (1, 2, 3, 10)
        self.eval_splits = ("id",) + tuple(f"ood_h{d}" for d in self.horizons)

    def generate(self, n_train, n_eval, seed):
        rng = np.random.default_rng(seed)
        G = self.G
        want = {"train": n_train, **{s: n_eval for s in self.eval_splits}}
        boards, masks, ks, keys, names = [], [], [], [], []
        count = {s: 0 for s in want}
        seen = set()
        while any(count[s] < want[s] for s in want):
            h, w = (int(v) for v in rng.integers(self.min_size, G + 1, size=2))
            cells = (rng.random((h, w)) < self.p).astype(np.uint8)
            key = (h, w, cells.tobytes())
            if key in seen:
                continue
            held = sha_bucket(key) < self.heldout_pct
            if held:
                todo = [s for s in self.eval_splits if count[s] < want[s]]
                if not todo:
                    continue
                s = todo[int(rng.integers(0, len(todo)))]
                k = int(rng.integers(1, self.k_max + 1)) if s == "id" else self.k_max + int(s[5:])
            else:
                if count["train"] >= want["train"]:
                    continue
                s, k = "train", int(rng.integers(1, self.k_max + 1))
            seen.add(key)
            count[s] += 1
            b = np.zeros((G, G), np.float32)
            m = np.zeros((G, G), np.float32)
            b[:h, :w], m[:h, :w] = cells, 1
            boards.append(b), masks.append(m), ks.append(k), keys.append(sha_key(key)), names.append(s)
        B, M, K = torch.tensor(np.stack(boards)), torch.tensor(np.stack(masks)), torch.tensor(ks)
        final = life_steps(B, M, K)
        cell = lambda bd: torch.where(M.bool(), bd.long() + DEAD, torch.full_like(bd.long(), PAD))
        kt = torch.stack([K // 10, K % 10], dim=1) + 3
        x = torch.cat([kt, cell(B).flatten(1)], dim=1)
        y = torch.cat([torch.full_like(kt, -100), torch.where(M.bool(), final.long() + DEAD,
                                                              torch.full_like(final.long(), -100)).flatten(1)], 1)
        out = {}
        for s in want:
            idx = [i for i, n in enumerate(names) if n == s]
            out[s] = Split(x[idx], y[idx], [keys[i] for i in idx])
        return out
