"""Unified task interface. Every task is a fixed-length token-to-token map (HRM-style):
x: (N, S) int64 input tokens, y: (N, S) int64 labels with -100 at unsupervised positions.
All data are generated procedurally from a fixed data seed (no downloads). Held-out splits are chosen
with a SHA-256 hash of the *defining object* (operand multiset, initial GoL pattern, maze, sudoku
solution), so train and held-out sets are disjoint by construction and re-verified in tests.
"""
import hashlib
import os
from dataclasses import dataclass, field

import torch

DATA_SEED = 1234  # the benchmark data are fixed; run seeds only change model init / batch order


def sha_bucket(obj, mod=100):
    return int(hashlib.sha256(repr(obj).encode()).hexdigest()[:12], 16) % mod


def sha_key(obj):
    return hashlib.sha256(repr(obj).encode()).hexdigest()


@dataclass
class Split:
    x: torch.Tensor
    y: torch.Tensor
    keys: list = field(default_factory=list)  # sha256 of the defining object of every example

    def __len__(self):
        return self.x.shape[0]


class Task:
    name = "base"
    vocab_size = 0
    seq_len = 0
    eval_splits = ("id",)   # all non-train splits; names starting with "ood" are out-of-distribution

    def __init__(self, **kw):
        self.kw = kw

    def generate(self, n_train, n_eval, seed=DATA_SEED):  # -> dict[str, Split]
        raise NotImplementedError

    def splits(self, n_train, n_eval, seed=DATA_SEED, cache=True):
        tag = sha_key((self.name, sorted(self.kw.items()), n_train, n_eval, seed))[:16]
        path = os.path.join(os.path.expanduser(os.environ.get("NANOLOOP_CACHE", "~/.cache/nanoloop")),
                            f"{self.name}-{tag}.pt")
        if cache and os.path.exists(path):
            d = torch.load(path, weights_only=False)
            return {k: Split(**v) for k, v in d.items()}
        out = self.generate(n_train, n_eval, seed)
        if cache:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save({k: vars(v) for k, v in out.items()}, path)
        return out

    def check(self, x, y, pred):
        """Per-example correctness (bool, shape (N,)). Default: exact match on supervised positions."""
        m = y != -100
        return ((pred == y) | ~m).all(dim=1)


def get_task(name, **kw):
    from .arithmetic import Arithmetic
    from .gol import GameOfLife
    from .maze import Maze
    from .sudoku import Sudoku
    tasks = {"arithmetic": Arithmetic, "gol": GameOfLife, "maze": Maze, "sudoku": Sudoku}
    return tasks[name](**kw)
