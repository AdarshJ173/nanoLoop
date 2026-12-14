"""Unified ID/OOD evaluation, test-time-compute sweeps and latent-trajectory diagnostics."""
import torch

from .flops import inference_flops
from .search import METHODS, latent_trajectory, ttc_predict


def _autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast(
        "cpu", enabled=False)


@torch.no_grad()
def evaluate(model, task, splits, names=None, steps=None, batch=1024, limit=None):
    """Exact-match / validity accuracy (%) on each eval split with the trained depth (or `steps`)."""
    model.eval()
    dev = next(model.parameters()).device
    out = {}
    for name in names or task.eval_splits:
        sp = splits[name]
        n = len(sp) if limit is None else min(limit, len(sp))
        ok = []
        for i in range(0, n, batch):
            x, y = sp.x[i:i + batch].to(dev), sp.y[i:i + batch]
            with _autocast(dev):
                pred = model(x, steps=steps)["logits"].argmax(-1).cpu()
            ok.append(task.check(x.cpu(), y, pred))
        out[name] = 100.0 * torch.cat(ok).float().mean().item()
    return out


@torch.no_grad()
def sweep_ttc(model, task, splits, names, methods=METHODS, mults=(1, 2, 4, 8), batch=512, limit=1000,
              eps=(0.05, 0.1, "q0.5"), noise=0.02, seed=0):
    """Accuracy vs. measured inference FLOPs for every TTC method and budget multiplier.
    Contraction is run once per eps setting and reported as method 'contraction@<eps>', with the share of
    examples that halted early (halt_frac) and the threshold actually used (eps_used, mean over batches)."""
    dev = next(model.parameters()).device
    eps = eps if isinstance(eps, (tuple, list)) else (eps,)
    runs = [(m, None) for m in methods if m != "contraction"]
    runs += [("contraction", e) for e in eps] if "contraction" in methods else []
    rows = []
    for name in names:
        sp = splits[name]
        n = min(limit, len(sp))
        base = inference_flops(model.c, sp.x.shape[1])
        for method, e in runs:
            for m in mults:
                ok, fl, halt, used = [], [], [], []
                step = max(1, batch // m)
                for i in range(0, n, step):
                    j = min(i + step, n)
                    x, y = sp.x[i:j].to(dev), sp.y[i:j]
                    info = {}
                    with _autocast(dev):
                        pred, f = ttc_predict(model, x, method, m, eps=e if e is not None else 0.05,
                                              noise=noise, seed=seed + i, info=info)
                    ok.append(task.check(x.cpu(), y, pred.cpu()))
                    fl.append(f * x.shape[0])
                    if info:
                        halt.append(info["halt_frac"] * x.shape[0])
                        used += [info["eps"]] if info["eps"] is not None else []
                acc = 100.0 * torch.cat(ok).float().mean().item()
                row = {"split": name, "method": method if e is None else f"contraction@{e}", "mult": m,
                       "acc": acc, "flops_per_example": sum(fl) / n, "flops_ratio": sum(fl) / n / base}
                if halt:
                    row.update(halt_frac=sum(halt) / n, eps_used=sum(used) / len(used) if used else None)
                rows.append(row)
    return rows


def stability(model, task, splits, name="id", n=256, n_cycles=64):
    dev = next(model.parameters()).device
    x = splits[name].x[:n].to(dev)
    return latent_trajectory(model, x, n_cycles=n_cycles)
