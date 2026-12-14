from dataclasses import replace

from nanoloop.flops import (flop_matched_dense_layers, inference_flops, layer_apps, layer_flops,
                            train_flops_per_example)
from nanoloop.model import ModelConfig


def loop_cfg(**kw):
    return ModelConfig(vocab_size=17, seq_len=20, d_model=256, n_layers=4, h_cycles=4, l_cycles=2, **kw)


def test_layer_apps_paper_formula():
    # one ACT step costs H*(L*n + n) layer applications = 6x an 8-layer dense pass (paper App. C.2)
    c = loop_cfg()
    assert layer_apps(c)[0] == 4 * (2 * 4 + 4) == 6 * 8
    assert layer_apps(replace(c, act_steps=3))[0] == 3 * 48


def test_flop_matched_dense_within_5pct():
    c = loop_cfg(act_steps=2)
    n = flop_matched_dense_layers(c, 20)
    dense = replace(c, arch="dense", n_layers=n)
    ratio = inference_flops(dense, 20) / inference_flops(c, 20)
    assert abs(ratio - 1) < 0.05 and n == 96


def test_truncation_reduces_backward_cost():
    full = loop_cfg(k_h=0, k_l=0)
    trunc = loop_cfg(k_h=2, k_l=2)
    f = inference_flops(full, 20)
    assert abs(train_flops_per_example(full, 20) / f - 3) < 0.01
    assert train_flops_per_example(trunc, 20) < 2.1 * f


def test_layer_flops_formula():
    c = loop_cfg()
    d, f, S = 256, 1024, 20
    assert layer_flops(c, S) == 2 * S * (3 * d * d + d * d + 3 * d * f) + 4 * S * S * d
