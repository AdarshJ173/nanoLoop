"""Test-time compute (TTC) strategies at matched inference FLOPs.

The unit of compute is one *base pass*: the trained number of ACT steps T (inference_flops(cfg, S)).
Every strategy is given a multiplier m (1, 2, 4, 8) and spends at most m base passes per example on
average; the exact FLOPs actually spent are returned with the predictions.

    blind        : run m*T ACT steps (depth).                                         [2609.39967]
    resample_y   : m parallel starts; start 0 is the normal init, starts 1.. replace the answer state
                   z_H by an isotropic Gaussian vector of the same per-position norm; pick max halting q.
    resample_z   : same, but resample the latent reasoning state z_L.                [2610.16427]
    contraction  : per-example adaptive depth. Stop an example once ||zH_t - zH_{t-1}|| / ||zH_t|| < eps;
                   the FLOPs saved on converged examples are spent on unconverged ones (global budget
                   m*T steps per example on average, per-example cap 4*m*T).        [2606.18206-style]
                   eps is a float (v0.2 default sweep: 0.05, 0.10) or "q<p>": the p-quantile of the batch's
                   step sizes at the first step where every example can halt (calibrated per model; v0.1's
                   fixed 0.01 sat below the trained models' residual floor, so nothing ever halted). The
                   first change is from the learned init, not a convergence signal, so an example may halt only
                   after T + 1 steps. `info` receives the share of examples that halted early.
    consistency  : m runs with relative latent noise u <- u + eta*|u|*e before each ACT step (run 0 is
                   clean); return the most frequent full prediction (ties -> highest mean halting q).
"""
from collections import Counter

import torch

from .flops import inference_flops

METHODS = ("blind", "resample_y", "resample_z", "contraction", "consistency")


@torch.no_grad()
def _run(model, xe, zH, zL, steps, noise=0.0):
    for _ in range(steps):
        if noise > 0:
            zH = zH + noise * zH.norm(dim=-1, keepdim=True) * torch.randn_like(zH)
            zL = zL + noise * zL.norm(dim=-1, keepdim=True) * torch.randn_like(zL)
        zH, zL = model.act_step(xe, zH, zL, grad=False)
    return zH, zL


def _resample_like(z):
    r = torch.randn_like(z)
    return r * (z.norm(dim=-1, keepdim=True) / r.norm(dim=-1, keepdim=True))


@torch.no_grad()
def ttc_predict(model, x, method="blind", mult=1, eps=0.05, noise=0.02, seed=0, info=None):
    """Returns (pred (N,S) long, mean inference FLOPs per example). `info` (dict) gets contraction stats."""
    model.eval()
    c = model.c
    T, (N, S) = c.act_steps, x.shape
    base = inference_flops(c, S)
    g = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=g)))
    xe = model.embed(x)
    if c.arch == "dense" or method == "blind":
        if c.arch == "dense":
            return model(x)["logits"].argmax(-1), base
        zH, zL = _run(model, xe, *model.init_carry(N, S), T * mult)
        return model.readout(zH)[0].argmax(-1), base * mult
    if method in ("resample_y", "resample_z", "consistency"):
        K = mult
        xr = xe.repeat(K, 1, 1)
        zH, zL = model.init_carry(N * K, S)
        if method != "consistency" and K > 1:
            tgt = zH if method == "resample_y" else zL
            tgt[N:] = _resample_like(tgt[N:])
        if method == "consistency":
            zH, zL = _run(model, xr[:N], zH[:N], zL[:N], T)  # clean run
            out = [(zH, zL)]
            if K > 1:
                out.append(_run(model, xr[N:], *model.init_carry(N * (K - 1), S), T, noise=noise))
            zH, zL = torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])
        else:
            zH, zL = _run(model, xr, zH, zL, T)
        logits, q = model.readout(zH)
        preds, q = logits.argmax(-1).view(K, N, S), q.view(K, N)
        if method != "consistency":
            return preds.gather(0, q.argmax(0)[None, :, None].expand(1, N, S))[0], base * mult
        out = torch.empty(N, S, dtype=torch.long, device=x.device)
        for i in range(N):
            votes = Counter(tuple(preds[k, i].tolist()) for k in range(K))
            top = max(votes.values())
            cands = [k for k in range(K) if votes[tuple(preds[k, i].tolist())] == top]
            out[i] = preds[max(cands, key=lambda k: q[k, i].item()), i]
        return out, base * mult
    if method == "contraction":
        zH, zL = model.init_carry(N, S)
        steps_done = torch.zeros(N, dtype=torch.long, device=x.device)
        active = torch.ones(N, dtype=torch.bool, device=x.device)
        halted = torch.zeros(N, dtype=torch.bool, device=x.device)
        change = torch.full((N,), float("inf"), device=x.device)
        budget, cap = N * T * mult, 4 * T * mult
        min_steps = T + 1  # at 1x the budget runs out first, so nothing halts early
        thr = None if isinstance(eps, str) else float(eps)
        while budget > 0 and active.any():
            idx = active.nonzero().squeeze(1)
            if idx.numel() > budget:  # spend the remainder on the least-converged examples
                idx = idx[change[idx].argsort(descending=True)[:budget]]
            h2, l2 = model.act_step(xe[idx], zH[idx], zL[idx], grad=False)
            change[idx] = ((h2 - zH[idx]).float().flatten(1).norm(dim=1) /
                           (h2.float().flatten(1).norm(dim=1) + 1e-8))
            zH[idx], zL[idx] = h2, l2
            steps_done[idx] += 1
            budget -= idx.numel()
            if thr is None and bool((steps_done >= min_steps).all()):
                thr = torch.quantile(change, float(eps[1:])).item()
            conv = (change < thr) & (steps_done >= min_steps) if thr is not None else torch.zeros_like(active)
            halted |= conv & active
            active &= ~(conv | (steps_done >= cap))
        if info is not None:
            info.update(halt_frac=halted.float().mean().item(), mean_steps=steps_done.float().mean().item(),
                        eps=thr)
        per_step = base / T
        return model.readout(zH)[0].argmax(-1), per_step * steps_done.float().mean().item()
    raise ValueError(method)


@torch.no_grad()
def latent_trajectory(model, x, n_cycles=64):
    """||z_H|| and relative step size ||dz_H||/||z_H|| per H-cycle over n_cycles cycles (stability test)."""
    model.eval()
    N, S = x.shape
    xe = model.embed(x)
    zH, zL = model.init_carry(N, S)
    norms, rel = [], []
    c = model.c
    steps = -(-n_cycles // c.h_cycles)
    for _ in range(steps):
        trace = []
        zH, zL = model.act_step(xe, zH, zL, grad=False, trace=trace)
        for t in trace:
            n = t["zH"].flatten(1).norm(dim=1)
            norms.append(n.mean().item())
            rel.append((t["dz"].flatten(1).norm(dim=1) / (n + 1e-8)).mean().item())
    finite = bool(torch.isfinite(zH).all())
    return {"norm": norms[:n_cycles], "rel_step": rel[:n_cycles], "finite": finite}
