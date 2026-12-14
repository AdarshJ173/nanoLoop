"""Single-device training loop (CUDA bf16 + optional torch.compile, or float32 CPU).

Logs everything needed for compute-normalized comparison: params, train FLOPs (exact, from flops.py),
inference FLOPs per example, wall seconds, physical vs. effective batch size and pre-clipping grad norms.
"""
import json
import math
import os
import subprocess
import time
from dataclasses import asdict, dataclass, field, replace

import torch

from .distill import distill_loss, teacher_flops_per_example
from .eval import evaluate
from .flops import inference_flops, layer_apps, train_flops_per_example
from .model import ModelConfig, NanoLoop
from .optim import EMA, grad_norm, lr_at, make_optimizer
from .tasks import get_task


@dataclass
class TrainConfig:
    name: str = "run"
    task: str = "arithmetic"
    task_kwargs: dict = field(default_factory=dict)
    n_train: int = 100_000
    n_eval: int = 2_000
    model: dict = field(default_factory=dict)       # ModelConfig overrides
    steps: int = 1000
    batch: int = 256                                  # physical micro-batch
    accum: int = 1                                    # effective batch = batch * accum
    optimizer: str = "adam_atan2"
    lr: float = 3e-4
    beta2: float = 0.95
    weight_decay: float = 0.1
    warmup: int = 100
    min_lr_ratio: float = 0.1
    schedule: str = "cosine"
    clip: float = 1.0
    ema: float = 0.999
    seed: int = 0
    compile: bool = False
    eval_every: int = 0
    eval_limit: int = 2000
    flop_budget: float = 0.0                         # if >0, stop once train FLOPs reach it
    init_from: str = ""                               # checkpoint to continue from
    distill: dict = field(default_factory=dict)       # {"deep_mult":2,"lam_kl":1.0,"lam_z":0.1}
    out_dir: str = "runs"
    log_every: int = 50


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=os.path.dirname(__file__)).decode().strip()
    except Exception:
        return "unknown"


def build(cfg: TrainConfig, device):
    task = get_task(cfg.task, **cfg.task_kwargs)
    mc = ModelConfig(vocab_size=task.vocab_size, seq_len=task.seq_len, **cfg.model)
    torch.manual_seed(cfg.seed)
    model = NanoLoop(mc).to(device)
    return task, mc, model


def train(cfg: TrainConfig, device=None, verbose=True, splits=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    task, mc, model = build(cfg, device)
    splits = splits or task.splits(cfg.n_train, cfg.n_eval)
    ema = EMA(model, cfg.ema)
    start_flops, start_step = 0.0, 0
    if cfg.init_from:
        ck = torch.load(cfg.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.model.load_state_dict(ck["ema"])
        start_flops = ck.get("train_flops", 0.0)
    opt = make_optimizer(model, cfg.optimizer, cfg.lr, (0.9, cfg.beta2), cfg.weight_decay)
    fwd = model
    if cfg.compile and device.type == "cuda":
        for i, layer in enumerate(model.layers):
            model.layers[i] = torch.compile(layer)
    S = task.seq_len
    per_ex = train_flops_per_example(mc, S)
    if cfg.distill:
        per_ex += teacher_flops_per_example(mc, S, cfg.distill.get("deep_mult", 2))
    xtr, ytr = splits["train"].x.to(device), splits["train"].y.to(device)
    gen = torch.Generator(device="cpu").manual_seed(10_000 + cfg.seed)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast(
        "cpu", enabled=False)
    log, gnorms, t0, flops = [], [], time.time(), start_flops
    model.reset_counters()
    done = 0
    step = 0
    for step in range(cfg.steps):
        if cfg.flop_budget and flops >= cfg.flop_budget:
            break
        lr = lr_at(step, cfg.steps, cfg.lr, cfg.warmup, cfg.min_lr_ratio, cfg.schedule)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        opt.zero_grad(set_to_none=True)
        tot, extra = 0.0, {}
        for _ in range(cfg.accum):
            idx = torch.randint(0, xtr.shape[0], (cfg.batch,), generator=gen).to(device)
            with autocast:
                if cfg.distill:
                    loss, extra = distill_loss(fwd, ema.model, xtr[idx], ytr[idx], **cfg.distill)
                else:
                    loss = fwd(xtr[idx], labels=ytr[idx])["loss"]
            (loss / cfg.accum).backward()
            tot += loss.item() / cfg.accum
        gn = grad_norm(model)
        gnorms.append(gn)
        if cfg.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
        opt.step()
        ema.update(model)
        done += 1
        flops += per_ex * cfg.batch * cfg.accum
        if not math.isfinite(tot):
            log.append({"step": step, "loss": tot, "diverged": True})
            break
        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            rec = {"step": step, "loss": round(tot, 5), "lr": lr, "grad_norm_preclip": round(gn, 4),
                   "train_flops": flops, "wall_sec": round(time.time() - t0, 1), **extra}
            if cfg.eval_every and step and step % cfg.eval_every == 0:
                rec["eval"] = evaluate(ema.model, task, splits, limit=cfg.eval_limit)
            log.append(rec)
            if verbose:
                print(json.dumps(rec), flush=True)
    wall = time.time() - t0
    n_fwd = max(1, done) * cfg.accum  # counters count layer applications per forward call (whole micro-batch)
    exp_f, exp_g = layer_apps(mc)
    if mc.arch == "loop" and mc.deep_sup == "depth":  # expectation over the random depth
        hs = range(mc.h_min, mc.h_max + 1)
        exp_f = sum(layer_apps(replace(mc, h_cycles=h, deep_sup=""))[0] for h in hs) / len(hs)
    measured = {"layer_apps_fwd_per_ex": model.apps_fwd / n_fwd, "layer_apps_grad_per_ex": model.apps_grad / n_fwd,
                "expected_layer_apps_fwd_per_ex": exp_f, "expected_layer_apps_grad_per_ex": exp_g}
    metrics = evaluate(ema.model, task, splits, limit=cfg.eval_limit)
    raw = evaluate(model, task, splits, limit=cfg.eval_limit)
    result = {
        "name": cfg.name, "task": cfg.task, "seed": cfg.seed, "arch": mc.arch, "update": mc.update,
        "params": model.num_params(), "train_flops": flops, "train_flops_this_run": flops - start_flops,
        "inference_flops_per_sample": inference_flops(mc, S), "wall_sec": round(wall, 1),
        "physical_batch_size": cfg.batch, "effective_batch_size": cfg.batch * cfg.accum,
        "steps_done": done, "measured_compute": measured, "grad_norm_preclip_mean": sum(gnorms) / max(1, len(gnorms)),
        "metrics": metrics, "metrics_raw_weights": raw,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "git_sha": git_sha(), "torch": torch.__version__,
        "model_config": mc.to_dict(), "train_config": asdict(cfg), "log": log,
    }
    os.makedirs(cfg.out_dir, exist_ok=True)
    torch.save({"model": {k: v for k, v in _plain_state(model).items()}, "ema": ema.model.state_dict(),
                "model_config": mc.to_dict(), "train_config": asdict(cfg), "train_flops": flops},
               os.path.join(cfg.out_dir, f"{cfg.name}.pt"))
    with open(os.path.join(cfg.out_dir, f"{cfg.name}.json"), "w") as f:
        json.dump(result, f, indent=1)
    return result, model, ema.model, task, splits


def _plain_state(model):
    """State dict with torch.compile '_orig_mod.' prefixes stripped."""
    return {k.replace("._orig_mod", ""): v for k, v in model.state_dict().items()}


def load(path, device=None, ema=True):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(path, map_location=device, weights_only=False)
    m = NanoLoop(ModelConfig(**ck["model_config"])).to(device)
    m.load_state_dict(ck["ema" if ema else "model"])
    return m.eval(), ck
