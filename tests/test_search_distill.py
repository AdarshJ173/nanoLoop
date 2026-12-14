import pytest
import torch

from nanoloop.distill import distill_loss
from nanoloop.flops import inference_flops
from nanoloop.optim import EMA
from nanoloop.search import METHODS, ttc_predict
from conftest import tiny


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("mult", [1, 2, 4])
def test_ttc_budget_respected(method, mult):
    m = tiny().eval()
    x = torch.randint(0, 17, (6, 12))
    pred, fl = ttc_predict(m, x, method, mult)
    base = inference_flops(m.c, 12)
    assert pred.shape == x.shape
    assert fl <= base * mult * 1.0001
    if method != "contraction":
        assert fl == pytest.approx(base * mult)


def test_blind_mult1_equals_plain_forward():
    m = tiny().eval()
    x = torch.randint(0, 17, (4, 12))
    pred, _ = ttc_predict(m, x, "blind", 1)
    assert torch.equal(pred, m(x)["logits"].argmax(-1))


def test_resample_start0_is_unperturbed_when_chosen():
    m = tiny().eval()
    x = torch.randint(0, 17, (4, 12))
    with torch.no_grad():
        m.q_head.weight.zero_()
        m.q_head.bias.zero_()  # all q equal -> argmax picks start 0 (normal init)
    pred, _ = ttc_predict(m, x, "resample_y", 4)
    assert torch.equal(pred, m(x)["logits"].argmax(-1))


def test_distill_loss_backward():
    s = tiny(act_steps=1)
    t = EMA(s, 0.9).model
    x = torch.randint(0, 17, (3, 12))
    y = torch.where(torch.rand(3, 12) < 0.5, x, torch.full_like(x, -100))
    loss, parts = distill_loss(s, t, x, y, deep_mult=2)
    loss.backward()
    assert torch.isfinite(loss) and parts["kl"] >= -1e-6 and s.embed.weight.grad is not None


def test_sweep_ttc_counts_exactly_limit_examples():
    """Regression: the last batch must not overrun `limit`, or measured FLOPs per example inflate."""
    from types import SimpleNamespace
    from nanoloop.eval import sweep_ttc
    m = tiny(vocab_size=17, seq_len=12).eval()
    x = torch.randint(0, 17, (50, 12))
    task = SimpleNamespace(check=lambda x, y, p: (p == y).all(1))
    sp = {}
    sp["ood"] = type("S", (), {"x": x, "y": x.clone(), "__len__": lambda self: 50})()
    rows = sweep_ttc(m, task, sp, ["ood"], mults=(1, 2, 4), batch=16, limit=37)
    for r in rows:
        assert r["flops_ratio"] <= r["mult"] * 1.0001, r
