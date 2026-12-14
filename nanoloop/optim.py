"""Optimizers, schedules, EMA.

Adam-atan2 (Everett et al. 2024, "Scaling Exponents Across Parameterizations and Optimizers", used by
HRM/TRM/2609.39967): replaces m/(sqrt(v)+eps) by a * atan2(m, b*sqrt(v)), which is scale-invariant and
needs no epsilon. Defaults a=1.27, b=1 as in that paper. Weight decay is decoupled (AdamW-style).
"""
import copy
import math

import torch


class AdamAtan2(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1, a=1.27, b=1.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay, a=a, b=b))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["t"], st["m"], st["v"] = 0, torch.zeros_like(p), torch.zeros_like(p)
                st["t"] += 1
                t, m, v = st["t"], st["m"], st["v"]
                m.lerp_(p.grad, 1 - b1)
                v.lerp_(p.grad.square(), 1 - b2)
                mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(torch.atan2(mh, g["b"] * vh.sqrt()), alpha=-g["lr"] * g["a"])


def make_optimizer(model, name="adam_atan2", lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1):
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    if name == "adam_atan2":
        return AdamAtan2(groups, lr=lr, betas=betas)
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, betas=betas)
    raise ValueError(name)


def lr_at(step, total, peak, warmup, min_ratio=0.1, kind="cosine"):
    """Linear warmup, then cosine decay to peak*min_ratio, or WSD (stable, then linear decay in last 20%)."""
    if step < warmup:
        return peak * (step + 1) / warmup
    frac = (step - warmup) / max(1, total - warmup)
    if kind == "cosine":
        return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    if kind == "wsd":
        return peak if frac < 0.8 else peak * (min_ratio + (1 - min_ratio) * (1 - frac) / 0.2)
    if kind == "constant":
        return peak
    raise ValueError(kind)


class EMA:
    """Exponential moving average of all parameters; evaluation uses the EMA copy."""

    def __init__(self, model, decay=0.999):
        self.decay, self.n = decay, 0
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.n += 1  # warmup: early averages do not drag in the random init on short runs
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p.detach(), 1 - d)


def grad_norm(model):
    """Global L2 norm of gradients (pre-clipping diagnostic)."""
    gs = [p.grad.detach().float().norm() for p in model.parameters() if p.grad is not None]
    return torch.stack(gs).norm().item() if gs else 0.0
