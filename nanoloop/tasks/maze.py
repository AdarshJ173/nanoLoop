"""Shortest-path maze (perfect mazes, so the shortest path is unique and exact-match grading is fair).

An n x n-cell maze is a random spanning tree (randomized Kruskal) drawn on a (2n+1) x (2n+1) wall grid, placed on a fixed
canvas of (2*n_max+1)^2 tokens (PAD outside). Start and goal are two random distinct cells.
Target: the same grid with every cell on the S->G path (excluding S and G) marked PATH.
Splits: train / id use n in [n_min, n_train_max] (id = held-out mazes by hash);
ood_n{n} use larger mazes n in (n_train_max, n_max] -- size extrapolation.
"""
from collections import deque

import numpy as np
import torch

from . import Split, Task, sha_bucket, sha_key

PAD, WALL, FREE, START, GOAL, PATH = 0, 1, 2, 3, 4, 5


def carve(rng, n):
    """Uniform-ish random spanning tree of the n x n cell grid (randomized Kruskal) -> perfect maze."""
    N = 2 * n + 1
    g = np.full((N, N), WALL, np.int64)
    g[1::2, 1::2] = FREE
    parent = list(range(n * n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    edges = [(r * n + c, r * n + c + 1) for r in range(n) for c in range(n - 1)]
    edges += [(r * n + c, (r + 1) * n + c) for r in range(n - 1) for c in range(n)]
    for k in rng.permutation(len(edges)):
        a, b = edges[k]
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            (r1, c1), (r2, c2) = divmod(a, n), divmod(b, n)
            g[r1 + r2 + 1, c1 + c2 + 1] = FREE
    return g


def bfs_path(g, s, t):
    prev, q = {s: None}, deque([s])
    while q:
        u = q.popleft()
        if u == t:
            break
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            v = (u[0] + dr, u[1] + dc)
            if 0 <= v[0] < g.shape[0] and 0 <= v[1] < g.shape[1] and g[v] != WALL and v not in prev:
                prev[v] = u
                q.append(v)
    path, u = [], t
    while u is not None:
        path.append(u)
        u = prev[u]
    return path[::-1]


class Maze(Task):
    name = "maze"
    vocab_size = 6

    def __init__(self, n_min=2, n_train_max=4, n_max=6, heldout_pct=10):
        super().__init__(n_min=n_min, n_train_max=n_train_max, n_max=n_max, heldout_pct=heldout_pct)
        self.n_min, self.n_train_max, self.n_max, self.heldout_pct = n_min, n_train_max, n_max, heldout_pct
        self.C = 2 * n_max + 1
        self.seq_len = self.C * self.C
        self.eval_splits = ("id",) + tuple(f"ood_n{n}" for n in range(n_train_max + 1, n_max + 1))

    def one(self, rng, n):
        g = carve(rng, n)
        cells = [(2 * r + 1, 2 * c + 1) for r in range(n) for c in range(n)]
        i, j = rng.choice(len(cells), size=2, replace=False)
        s, t = cells[i], cells[j]
        x = np.full((self.C, self.C), PAD, np.int64)
        x[: g.shape[0], : g.shape[1]] = g
        x[s], x[t] = START, GOAL
        y = np.full((self.C, self.C), -100, np.int64)
        y[: g.shape[0], : g.shape[1]] = x[: g.shape[0], : g.shape[1]]
        for p in bfs_path(g, s, t)[1:-1]:
            y[p] = PATH
        return x.flatten(), y.flatten()

    def generate(self, n_train, n_eval, seed):
        rng = np.random.default_rng(seed)
        want = {"train": n_train, **{s: n_eval for s in self.eval_splits}}
        buf = {s: ([], [], []) for s in want}
        seen = set()
        while any(len(buf[s][0]) < want[s] for s in want):
            todo = [s for s in want if len(buf[s][0]) < want[s]]
            s = todo[int(rng.integers(0, len(todo)))]
            n = int(s[5:]) if s.startswith("ood_n") else int(rng.integers(self.n_min, self.n_train_max + 1))
            x, y = self.one(rng, n)
            key = x.tobytes()
            if key in seen:
                continue
            held = sha_bucket(key) < self.heldout_pct
            if s.startswith("ood_n") or held == (s == "id"):
                seen.add(key)
                buf[s][0].append(x), buf[s][1].append(y), buf[s][2].append(sha_key(key))
        return {s: Split(torch.tensor(np.stack(a)), torch.tensor(np.stack(b)), c) for s, (a, b, c) in buf.items()}
