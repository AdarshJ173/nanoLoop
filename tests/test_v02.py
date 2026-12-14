"""v0.2: stabilizer-part switches, deep supervision (random training depth), calibrated contraction."""
from dataclasses import replace

import pytest
import torch

from nanoloop import presets
from nanoloop.flops import inference_flops, layer_apps, train_flops_per_example
from nanoloop.model import ModelConfig
from nanoloop.report import verdict
from nanoloop.search import ttc_predict
from conftest import tiny


def test_stab_without_parts_equals_naive():
    x = torch.randint(0, 17, (3, 12))
    a = tiny(update="naive").eval()
    b = tiny(update="stabilized", stab="").eval()
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        assert torch.allclose(a(x)["logits"], b(x)["logits"], atol=1e-5)


def test_bound_only_limits_relative_step():
    m = tiny(update="stabilized", stab="bound", tau=0.3).eval()
    z, cand = torch.randn(2, 12, 32), 50 * torch.randn(2, 12, 32)
    new = m._update(z, cand, z, "H")
    r = (new - z).norm(dim=-1) / z.norm(dim=-1)
    assert (r <= 0.3 + 1e-4).all()


def test_full_stab_parts_match_default():
    x = torch.randint(0, 17, (3, 12))
    a, b = tiny().eval(), tiny(stab="norm+gate+bound").eval()
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        assert torch.allclose(a(x)["logits"], b(x)["logits"])


@pytest.mark.parametrize("update", ["naive", "stabilized"])
def test_deep_sup_zero_expected_flop_leak(update):
    c = ModelConfig(vocab_size=17, seq_len=20, update=update)
    ds = replace(c, deep_sup="depth", h_min=2, h_max=6)
    assert train_flops_per_example(ds, 20) == pytest.approx(train_flops_per_example(c, 20), rel=1e-12)
    assert inference_flops(ds, 20) == inference_flops(c, 20)


def test_deep_sup_random_depth_counters_and_grads():
    m = tiny(update="naive", deep_sup="depth", h_min=2, h_max=6).train()
    x = torch.randint(0, 17, (2, 12))
    torch.manual_seed(1)
    fwd = []
    for _ in range(300):
        m.reset_counters()
        out = m(x, labels=x)
        fwd.append(m.apps_fwd)
        assert m.apps_grad == layer_apps(m.c)[1]  # backward cost never changes
    assert set(fwd) == {h * 3 * 2 for h in range(2, 7)}
    assert abs(sum(fwd) / len(fwd) - layer_apps(m.c)[0]) < 1.0  # mean depth = h_cycles
    out["loss"].backward()
    assert all(p.grad is not None for p in m.layers.parameters())


def test_deep_sup_eval_uses_fixed_depth():
    x = torch.randint(0, 17, (3, 12))
    a, b = tiny(update="naive").eval(), tiny(update="naive", deep_sup="depth").eval()
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        assert torch.equal(a(x)["logits"], b(x)["logits"])


@pytest.mark.parametrize("mult", [2, 4])
def test_contraction_large_eps_halts_everyone_after_one_extra_step(mult):
    m = tiny().eval()
    x = torch.randint(0, 17, (8, 12))
    info = {}
    _, fl = ttc_predict(m, x, "contraction", mult, eps=1e9, info=info)
    assert info["halt_frac"] == 1.0 and info["mean_steps"] == 2
    assert fl == pytest.approx(2 * inference_flops(m.c, 12))


def test_contraction_tiny_eps_never_halts_and_respects_budget():
    m = tiny().eval()
    x = torch.randint(0, 17, (8, 12))
    info = {}
    _, fl = ttc_predict(m, x, "contraction", 4, eps=0.0, info=info)
    assert info["halt_frac"] == 0.0 and fl <= 4 * inference_flops(m.c, 12) * 1.0001


def test_contraction_quantile_halts_about_that_share():
    m = tiny().eval()
    x = torch.randint(0, 17, (40, 12))
    info = {}
    _, fl = ttc_predict(m, x, "contraction", 4, eps="q0.5", info=info)
    assert 0.3 <= info["halt_frac"] <= 1.0 and info["eps"] is not None
    assert fl <= 4 * inference_flops(m.c, 12) * 1.0001


def test_contraction_1x_never_halts_early():
    m = tiny().eval()
    info = {}
    ttc_predict(m, torch.randint(0, 17, (5, 12)), "contraction", 1, eps=1e9, info=info)
    assert info["halt_frac"] == 0.0


def test_sweep_reports_each_contraction_eps_with_halt_share():
    from types import SimpleNamespace
    from nanoloop.eval import sweep_ttc
    m = tiny().eval()
    x = torch.randint(0, 17, (20, 12))
    sp = {"ood": type("S", (), {"x": x, "y": x.clone(), "__len__": lambda self: 20})()}
    task = SimpleNamespace(check=lambda x, y, p: (p == y).all(1))
    rows = sweep_ttc(m, task, sp, ["ood"], methods=("blind", "contraction"), mults=(1, 2), batch=8)
    names = {r["method"] for r in rows}
    assert names == {"blind", "contraction@0.05", "contraction@0.1", "contraction@q0.5"}
    assert all("halt_frac" in r for r in rows if r["method"].startswith("contraction"))


def test_presets_v02_variants():
    S, V = 20, 17
    naive = presets.model_for("loop_naive", "gol", S, V)
    assert presets.model_for("naive_bound", "gol", S, V)["stab"] == "bound"
    assert presets.model_for("naive_gate", "gol", S, V)["update"] == "stabilized"
    assert presets.model_for("naive_cdrop", "gol", S, V)["dropout_core"] > 0
    assert presets.model_for("naive_noise", "gol", S, V)["state_noise"] > 0
    ds = presets.model_for("loop_deepsup", "gol", S, V)
    assert {k: v for k, v in ds.items() if k not in ("deep_sup", "h_min", "h_max")} == naive
    a, b = ModelConfig(vocab_size=V, seq_len=S, **naive), ModelConfig(vocab_size=V, seq_len=S, **ds)
    assert train_flops_per_example(a, S) == pytest.approx(train_flops_per_example(b, S))


def test_win_rule_five_seeds():
    assert verdict([3.0, 4.0, 3.5, 3.2, 3.8], 2.5) == "WIN"
    assert verdict([3.0, 4.0, -0.1, 3.2, 3.8], 2.5) == "no clear difference"
    assert verdict([-3.0, -4.0, -3.5, -3.2, -3.8], 2.5) == "LOSS"
