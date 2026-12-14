import pytest
import torch

from nanoloop.flops import layer_apps
from nanoloop.model import Layer
from conftest import tiny


@pytest.mark.parametrize("arch,update", [("dense", "naive"), ("loop", "naive"), ("loop", "accum"),
                                         ("loop", "stabilized")])
def test_shapes_and_loss(arch, update):
    m = tiny(arch=arch, update=update, act_steps=2)
    x = torch.randint(0, 17, (3, 12))
    y = torch.where(torch.rand(3, 12) < 0.5, x, torch.full_like(x, -100))
    out = m(x, labels=y, return_states=True)
    assert out["logits"].shape == (3, 12, 17) and out["q"].shape == (3,)
    assert out["zH"].shape == (3, 12, 32) and torch.isfinite(out["loss"])
    out["loss"].backward()


def _record_updates(m):
    log = []
    orig = m._update

    def rec(z, cand, gate_in, which):
        o = orig(z, cand, gate_in, which)
        log.append((which, o.grad_fn is not None))
        return o
    m._update = rec
    return log


@pytest.mark.parametrize("kl,kh", [(2, 2), (1, 1), (1, 3), (0, 0)])
def test_gradient_horizon_exact(kl, kh):
    """Only the final K_H H-cycles, and within them the final K_L L-cycles, carry autograd history."""
    m = tiny(k_l=kl, k_h=kh)
    m.train()
    log = _record_updates(m)
    m(torch.randint(0, 17, (2, 12)), labels=torch.randint(0, 17, (2, 12)))
    H, L = 4, 2
    KH, KL = (H if kh <= 0 else kh), (L if kl <= 0 else kl)
    assert len(log) == H * (L + 1)
    for h in range(H):
        cyc = log[h * (L + 1):(h + 1) * (L + 1)]
        for l in range(L):
            assert cyc[l] == ("L", h >= H - KH and l >= L - KL), (h, l, cyc)
        assert cyc[L] == ("H", h >= H - KH), (h, cyc)


def test_truncated_horizon_blocks_grad_to_initial_state():
    for kh, expect in [(2, False), (0, True)]:
        m = tiny(k_h=kh, k_l=0 if kh == 0 else 2)
        m(torch.randint(0, 17, (2, 12)), labels=torch.randint(0, 17, (2, 12)))["loss"].backward()
        got = m.zL0.grad is not None and m.zL0.grad.abs().sum() > 0
        assert got == expect


def test_recurrence_consistent_dropout():
    m = tiny(dropout_core=0.2, dropout_state=0.2)
    m.train()
    seen = []
    orig = Layer.forward

    def spy(self, h, rope, mk=None):
        seen.append((id(self), mk["qkv"][0].clone()))
        return orig(self, h, rope, mk)
    Layer.forward = spy
    try:
        x = torch.randint(0, 17, (2, 12))
        m(x, labels=x)
        first = list(seen)
        seen.clear()
        m(x, labels=x)
        second = list(seen)
    finally:
        Layer.forward = orig
    for lid in {i for i, _ in first}:
        masks = [mk for i, mk in first if i == lid]
        assert len(masks) == 4 * 3  # every block application in the trajectory
        assert all(torch.equal(masks[0], k) for k in masks), "mask changed across recurrent cycles"
    a = [mk for i, mk in first if i == first[0][0]][0]
    b = [mk for i, mk in second if i == first[0][0]][0]
    assert not torch.equal(a, b), "mask must be resampled for a new batch/step"


def test_layer_app_counters_match_flops_module():
    for arch in ("dense", "loop"):
        m = tiny(arch=arch, act_steps=2, k_l=1, k_h=3)
        m.train()
        m.reset_counters()
        m(torch.randint(0, 17, (2, 12)), labels=torch.randint(0, 17, (2, 12)))
        assert (m.apps_fwd, m.apps_grad) == layer_apps(m.c)


@pytest.mark.parametrize("update", ["stabilized", "naive"])
def test_stability_64_cycles(update):
    from nanoloop.search import latent_trajectory
    m = tiny(update=update)
    tr = latent_trajectory(m, torch.randint(0, 17, (4, 12)), n_cycles=64)
    assert tr["finite"] and len(tr["norm"]) == 64
    assert max(tr["norm"]) < 1e4


def test_accum_update_is_unbounded_control():
    from nanoloop.search import latent_trajectory
    tr = latent_trajectory(tiny(update="accum"), torch.randint(0, 17, (4, 12)), n_cycles=64)
    assert tr["norm"][-1] > 4 * tr["norm"][3]  # norm keeps growing without bounding/normalization


def test_bounded_update_respects_tau():
    m = tiny()
    m.norm_L = torch.nn.Identity()  # inspect the pre-norm update
    z = torch.randn(2, 12, 32)
    with torch.no_grad():
        m.gate_L.weight.zero_()
        m.gate_L.bias.fill_(50.0)  # alpha = 1
        big = m._update(z, z + 100 * torch.randn(2, 12, 32), z, "L") - z
        small_d = 0.01 * torch.randn(2, 12, 32)
        small = m._update(z, z + small_d, z, "L") - z
    r = big.norm(dim=-1) / z.norm(dim=-1)
    assert torch.allclose(r, torch.full_like(r, 0.7), atol=1e-4)  # clipped exactly at tau
    assert torch.allclose(small, small_d, atol=1e-6)               # small updates untouched
