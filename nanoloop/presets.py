"""Benchmark presets: the exact model variants and per-task budgets used for leaderboard/results.

Scale note: the reference recipe (2609.39967) trains a 13.6M-param, d=512 shared block with up to 16 ACT
steps for hours per task. nanoLoop's speedrun keeps the recipe's structure -- shared 4-layer post-norm
block, (H, L) = (4, 2), (K_L, K_H) = (2, 2), tau = 0.7, gated update, post-cycle RMSNorm, consistent
dropout, relative state noise, Adam-atan2, EMA -- but runs it at d=256 with 1 ACT step per example so
that a full 3-seed table fits in a few GPU-hours. Every number is reported with its exact FLOPs.
"""
from dataclasses import replace

from .flops import flop_matched_dense_layers
from .model import ModelConfig

BASE = dict(d_model=256, n_heads=4, n_layers=4, ffn_mult=4.0, h_cycles=4, l_cycles=2, k_h=2, k_l=2,
            act_steps=1, tau=0.7)

# task -> (task kwargs, train hyper-parameters, dropout_core, dropout_state, state_noise)
TASKS = {
    "arithmetic": (dict(), dict(n_train=200_000, steps=1500, batch=1024, lr=5e-4, weight_decay=1.0,
                                min_lr_ratio=0.01, beta2=0.95, warmup=150), 0.025, 0.01, 0.005),
    "gol": (dict(grid_max=8, k_max=4), dict(n_train=100_000, steps=800, batch=512, lr=5e-4, weight_decay=0.1,
                                          min_lr_ratio=0.1, beta2=0.95, warmup=80), 0.1, 0.0, 0.005),
    "maze": (dict(n_min=2, n_train_max=4, n_max=5), dict(n_train=100_000, steps=800, batch=512, lr=5e-4,
                                                         weight_decay=0.1, min_lr_ratio=0.01, beta2=0.995,
                                                         warmup=80), 0.01, 0.0, 0.005),
    "sudoku": (dict(train_tier="easy"), dict(n_train=100_000, steps=800, batch=512, lr=3e-4, weight_decay=0.1,
                                            min_lr_ratio=1.0, beta2=0.95, warmup=80), 0.01, 0.0, 0.005),
}

VARIANTS = ("dense_param", "dense_flop", "loop_naive", "loop_stab", "loop_deepsup")
# Stabilizer ablation (v0.2): Loop-Naive plus exactly one stabilizer each.
ABLATIONS = ("naive_bound", "naive_gate", "naive_cdrop", "naive_noise")
LABELS = {"dense_param": "Dense-ParamMatched", "dense_flop": "Dense-FLOPMatched", "loop_naive": "Loop-Naive",
          "loop_stab": "Loop-Stabilized", "loop_deepsup": "Loop-DeepSup",
          "naive_bound": "Naive + bounded update", "naive_gate": "Naive + learned gate",
          "naive_cdrop": "Naive + consistent dropout", "naive_noise": "Naive + state noise"}


def model_for(variant, task, seq_len, vocab_size, **over):
    _, _, dc, ds, eta = TASKS[task]
    base = dict(BASE, **over)
    stab = dict(base, arch="loop", update="stabilized", dropout_core=dc, dropout_state=ds, state_noise=eta)
    if variant == "loop_stab":
        return stab
    naive = dict(stab, update="naive", dropout_core=0.0, dropout_state=0.0, state_noise=0.0)
    if variant == "loop_naive":  # same shared block and schedule, HRM/TRM base recurrence, no stabilizers
        return naive
    if variant == "loop_deepsup":  # Loop-Naive + random training depth H ~ U{2..6} (mean 4 = h_cycles)
        return dict(naive, deep_sup="depth", h_min=2, h_max=6)
    if variant in ("naive_bound", "naive_gate"):  # stabilized update with only one part on (no RMSNorm)
        return dict(naive, update="stabilized", stab=variant.split("_")[1])
    if variant == "naive_cdrop":
        return dict(naive, dropout_core=dc, dropout_state=ds)
    if variant == "naive_noise":
        return dict(naive, state_noise=eta)
    if variant == "dense_param":  # same parameter count: the n-layer block applied once
        return dict(base, arch="dense", dropout_core=dc)
    if variant == "dense_flop":   # same width, depth chosen so forward FLOPs match loop_stab
        loop = ModelConfig(vocab_size=vocab_size, seq_len=seq_len, **stab)
        return dict(base, arch="dense", dropout_core=dc, norm="pre",  # 48-layer post-norm stack does not train
                    n_layers=flop_matched_dense_layers(loop, seq_len))
    raise ValueError(variant)


def train_config(variant, task, seed, **over):
    from .tasks import get_task
    from .train import TrainConfig
    tkw, hp, *_ = TASKS[task]
    t = get_task(task, **tkw)
    model_over = over.pop("model", {})
    cfg = TrainConfig(name=f"{task}-{variant}-s{seed}", task=task, task_kwargs=tkw, seed=seed,
                      model=model_for(variant, task, t.seq_len, t.vocab_size, **model_over), **hp)
    return replace(cfg, **over)
