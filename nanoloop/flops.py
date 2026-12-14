"""Exact FLOP and layer-application accounting.

Convention: matmul FLOPs only (1 multiply-add = 2 FLOPs); element-wise ops, norms and softmax are
ignored, as in standard Transformer FLOP accounting. Backward = 2x forward for every operation run with
autograd enabled (the truncated gradient horizon makes this much smaller than 3x forward for loops).

Per layer application on a length-S sequence (d = d_model, f = SwiGLU hidden):
    qkv 6Sd^2 + out-proj 2Sd^2 + scores/values 4S^2 d + SwiGLU (2*2Sdf + 2Sfd) = 8Sd^2 + 6Sdf + 4S^2 d
Per ACT step of a loop: H*(L+1) block applications (each n_layers layers), H*(L+1) gates (2Sd each,
stabilized only) and one readout (2SdV + 2d). Dense: n_layers applications + one readout.
"""
from dataclasses import replace


def layer_flops(c, S):
    d, f = c.d_model, int(c.ffn_mult * c.d_model)
    return 8 * S * d * d + 6 * S * d * f + 4 * S * S * d


def readout_flops(c, S):
    return 2 * S * c.d_model * c.vocab_size + 2 * c.d_model


def updates_per_step(c):
    return c.h_cycles * (c.l_cycles + 1)


def layer_apps(c, steps=None):
    """(forward layer applications, grad-enabled layer applications) per example."""
    if c.arch == "dense":
        return c.n_layers, c.n_layers
    T = steps or c.act_steps
    kh = c.h_cycles if c.k_h <= 0 else min(c.k_h, c.h_cycles)
    kl = c.l_cycles if c.k_l <= 0 else min(c.k_l, c.l_cycles)
    return T * updates_per_step(c) * c.n_layers, T * kh * (kl + 1) * c.n_layers


def gated(c):
    """Whether the update has a learned gate (stabilized update with the 'gate' part on)."""
    return c.arch == "loop" and c.update == "stabilized" and "gate" in getattr(c, "stab", "bound+gate+norm")


def inference_flops(c, S, steps=None):
    """Forward FLOPs per example (what test-time compute is measured in)."""
    if c.arch == "dense":
        return c.n_layers * layer_flops(c, S) + readout_flops(c, S)
    T = steps or c.act_steps
    gate = 2 * S * c.d_model * updates_per_step(c) if gated(c) else 0
    return T * (updates_per_step(c) * c.n_layers * layer_flops(c, S) + gate + readout_flops(c, S))


def train_flops_per_example(c, S):
    """Forward + backward FLOPs for one training example (one optimizer contribution).
    Under deep supervision (random H-cycles per batch) this is the expectation over H ~ U{h_min..h_max}."""
    if c.arch == "loop" and getattr(c, "deep_sup", "") == "depth":
        hs = range(c.h_min, c.h_max + 1)
        return sum(train_flops_per_example(replace(c, h_cycles=h, deep_sup=""), S) for h in hs) / len(hs)
    fwd = inference_flops(c, S)
    apps_f, apps_g = layer_apps(c)
    T = 1 if c.arch == "dense" else c.act_steps
    kh = c.h_cycles if c.k_h <= 0 else min(c.k_h, c.h_cycles)
    kl = c.l_cycles if c.k_l <= 0 else min(c.k_l, c.l_cycles)
    gate_g = 2 * S * c.d_model * T * kh * (kl + 1) if gated(c) else 0
    return fwd + 2 * (apps_g * layer_flops(c, S) + gate_g + T * readout_flops(c, S))


def flop_matched_dense_layers(loop_cfg, S):
    """Number of dense layers (same width) whose forward FLOPs best match the loop's forward FLOPs."""
    target = inference_flops(loop_cfg, S)
    dense = replace(loop_cfg, arch="dense", n_layers=1)
    per = layer_flops(dense, S)
    return max(1, round((target - readout_flops(dense, S)) / per))


def fmt(x):
    for unit, s in ((1e15, "P"), (1e12, "T"), (1e9, "G"), (1e6, "M")):
        if x >= unit:
            return f"{x / unit:.2f}{s}"
    return f"{x:.0f}"
