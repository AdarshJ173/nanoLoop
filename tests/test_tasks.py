import pytest
import torch

from nanoloop.tasks import get_task
from nanoloop.tasks.arithmetic import multiset
from nanoloop.tasks.gol import life_steps

CFG = {"arithmetic": {}, "gol": {"grid_max": 8}, "maze": {"n_max": 5, "n_train_max": 3},
       "sudoku": {}}


@pytest.fixture(scope="module", params=list(CFG))
def task_splits(request):
    t = get_task(request.param, **CFG[request.param])
    return t, t.splits(3000, 300)


def test_shapes_and_oracle(task_splits):
    t, s = task_splits
    assert set(s) == {"train", *t.eval_splits}
    for name, sp in s.items():
        assert sp.x.shape == sp.y.shape == (len(sp), t.seq_len)
        assert int(sp.x.max()) < t.vocab_size and int(sp.x.min()) >= 0
        oracle = torch.where(sp.y == -100, sp.x, sp.y)
        assert t.check(sp.x, sp.y, oracle).all(), name


def test_wrong_answers_fail(task_splits):
    t, s = task_splits
    sp = s[t.eval_splits[0]]
    bad = torch.where(sp.y == -100, sp.x, torch.zeros_like(sp.y))  # PAD everywhere supervised
    assert not t.check(sp.x, sp.y, bad).any()


def test_heldout_disjoint_by_hash(task_splits):
    t, s = task_splits
    train = set(s["train"].keys)
    for name in t.eval_splits:
        assert not (set(s[name].keys) & train), f"leak: {name}"


def test_deterministic(task_splits):
    t, s = task_splits
    again = t.generate(3000, 300, seed=1234)
    assert torch.equal(again["train"].x, s["train"].x)


def test_arithmetic_ood_rules():
    t = get_task("arithmetic")
    s = t.splits(3000, 300)
    val = lambda x: [int("".join(str(v - 1) for v in r[r.index(12) + 1:r.index(12) + 4])) for r in x.tolist()]
    assert max(val(s["train"].x)) <= 101 and max(val(s["id"].x)) <= 101
    assert min(val(s["ood"].x)) >= 102 and max(val(s["ood"].x)) <= 201
    ms = lambda x: {multiset(r[:r.index(12)]) for r in x.tolist()}
    assert not (ms(s["train"].x) & (ms(s["id"].x) | ms(s["ood"].x)))


def test_gol_rules_blinker_and_horizons():
    b = torch.zeros(1, 5, 5)
    b[0, 2, 1:4] = 1
    m = torch.ones(1, 5, 5)
    one = life_steps(b, m, torch.tensor([1]))
    assert one[0, 1:4, 2].sum() == 3 and one.sum() == 3
    assert torch.equal(life_steps(b, m, torch.tensor([2])), b)
    t = get_task("gol", grid_max=8, k_max=4)
    s = t.splits(3000, 300)
    k = lambda sp: ((sp.x[:, 0] - 3) * 10 + sp.x[:, 1] - 3)
    assert k(s["train"]).max() <= 4 and set(k(s["ood_h10"]).tolist()) == {14}


def test_maze_ood_is_larger():
    t = get_task("maze", n_max=5, n_train_max=3)
    s = t.splits(3000, 300)
    extent = lambda sp: int((sp.x != 0).any(dim=0).sum())
    assert extent(s["ood_n5"]) > extent(s["train"])


def _grid_spanning_trees(n):
    """Kirchhoff's matrix-tree theorem on the n x n grid graph (the maze carver samples these)."""
    import numpy as np
    k = n * n
    lap = np.zeros((k, k))
    for r in range(n):
        for c in range(n):
            i = r * n + c
            for dr, dc in ((0, 1), (1, 0)):
                rr, cc = r + dr, c + dc
                if rr < n and cc < n:
                    j = rr * n + cc
                    lap[i, i] += 1; lap[j, j] += 1; lap[i, j] -= 1; lap[j, i] -= 1
    return round(float(np.linalg.det(lap[1:, 1:])))


def test_maze_preset_has_enough_unique_puzzles():
    """The generator dedups puzzles, so the preset's n_train must fit the pool or it never ends."""
    from nanoloop import presets
    tkw, hp, *_ = presets.TASKS["maze"]
    pool = sum(_grid_spanning_trees(n) * (n * n) * (n * n - 1)
               for n in range(tkw["n_min"], tkw["n_train_max"] + 1))
    assert _grid_spanning_trees(3) == 192
    assert pool * 0.9 > 2 * hp["n_train"]
