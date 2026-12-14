"""Reproducible runner for the full nanoLoop benchmark (Phase 1 baselines + ablations, Phase 2 hypotheses).

Every job writes leaderboard/results/<name>.json as soon as it finishes and is skipped if that file
already exists, so the runner can be killed and resumed at any point without losing GPU work.

    python experiments/run_speedrun.py --phase 1            # core table + stress ablations
    python experiments/run_speedrun.py --phase 2            # TTC showdown + self-distillation kill test
    python experiments/run_speedrun.py --phase 1 --dry-run  # list jobs and FLOP estimates only
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from nanoloop import presets  # noqa: E402
from nanoloop.eval import evaluate, stability, sweep_ttc  # noqa: E402
from nanoloop.model import ModelConfig  # noqa: E402
from nanoloop.report import RESULTS  # noqa: E402
from nanoloop.tasks import get_task  # noqa: E402
from nanoloop.train import load, train  # noqa: E402

CKPT = os.environ.get("NANOLOOP_CKPT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                    "runs"))
SEEDS = (0, 1, 2)
DATA = {"n_eval": 2000, "n_train": None, "max_batch": None, "model": {}}  # --smoke shrinks the datasets


def cfg_for(variant, task, seed, **over):
    over["model"] = {**DATA["model"], **over.get("model", {})}
    cfg = presets.train_config(variant, task, seed, **over)
    cfg = replace(cfg, n_train=DATA["n_train"] or cfg.n_train, n_eval=DATA["n_eval"])
    return replace(cfg, batch=min(cfg.batch, DATA["max_batch"])) if DATA["max_batch"] else cfg


def data(task):
    tkw, hp, *_ = presets.TASKS[task]
    t = get_task(task, **tkw)
    return t, t.splits(DATA["n_train"] or hp["n_train"], DATA["n_eval"])


def out_path(name):
    return os.path.join(RESULTS, f"{name}.json")


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    tmp = out_path(name) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, out_path(name))
    print(f"[saved] {name}", flush=True)


def train_job(cfg, tags, scale=1.0):
    cfg = replace(cfg, out_dir=CKPT, steps=max(1, int(cfg.steps * scale)), compile=torch.cuda.is_available())
    r, *_ = train(cfg, verbose=True)
    r["kind"], r["tags"] = "train", tags
    r["log"] = r["log"][:: max(1, len(r["log"]) // 20)]
    save(cfg.name, r)


# ------------------------------------------------------------------------------------------- phase 1
def phase1_jobs(a):
    jobs = []
    for task in a.tasks:
        for v in presets.VARIANTS:
            seeds = SEEDS if (v in ("loop_stab", "dense_flop") or task in a.all_seed_tasks) else SEEDS[:1]
            for s in seeds:
                cfg = cfg_for(v, task, s)
                if v == "dense_flop" and cfg.batch > 64:  # 48-layer net: halve the physical batch to fit 24 GB;
                    cfg = replace(cfg, batch=cfg.batch // 2, accum=cfg.accum * 2)  # effective batch unchanged
                jobs.append((cfg.name, lambda c=cfg, v=v, t=task: train_job(
                    c, {"experiment": "core", "variant": v, "task": t}, a.scale)))
    t = "arithmetic"
    for kl, kh in [(1, 1), (1, 3), (0, 0)]:  # (2,2) is the core loop_stab row
        cfg = cfg_for("loop_stab", t, 0, model={"k_l": kl, "k_h": kh})
        cfg = replace(cfg, name=f"{t}-horizon-kl{kl}-kh{kh}-s0")
        jobs.append((cfg.name, lambda c=cfg, kl=kl, kh=kh: train_job(
            c, {"experiment": "horizon", "variant": "loop_stab", "task": t, "k_l": kl, "k_h": kh}, a.scale)))
    t = "gol"
    base = cfg_for("loop_stab", t, 0)
    for acc in (4,):
        cfg = replace(base, name=f"{t}-accum{acc}-s0", batch=base.batch // acc, accum=acc)
        jobs.append((cfg.name, lambda c=cfg, acc=acc: train_job(
            c, {"experiment": "batch", "variant": "loop_stab", "task": t, "accum": acc}, a.scale)))
    for task in a.tasks:
        jobs.append((f"{task}-stability", lambda t=task: stability_job(t)))
    return jobs


def stability_job(task):
    t, sp = data(task)
    out = {"kind": "stability", "tags": {"experiment": "stability", "task": task}, "runs": {}}
    for v in ("loop_naive", "loop_stab"):
        p = os.path.join(CKPT, f"{task}-{v}-s0.pt")
        if not os.path.exists(p):
            continue
        m, _ = load(p)
        tr = stability(m, t, sp, "id", n=256, n_cycles=64)
        acc = {f"cycles_{4 * k}": evaluate(m, t, sp, steps=k, limit=1000) for k in (1, 2, 4, 8, 16)}
        out["runs"][v] = {**tr, "acc_vs_steps": acc}
    torch.manual_seed(0)  # untrained unbounded residual control
    m = presets.model_for("loop_stab", task, t.seq_len, t.vocab_size, **DATA["model"])
    from nanoloop.model import NanoLoop
    for upd in ("accum", "stabilized"):
        mm = NanoLoop(ModelConfig(vocab_size=t.vocab_size, seq_len=t.seq_len, **dict(m, update=upd)))
        mm = mm.to("cuda" if torch.cuda.is_available() else "cpu")
        out["runs"][f"untrained_{upd}"] = stability(mm, t, sp, "id", n=256, n_cycles=64)
    save(f"{task}-stability", out)


# ------------------------------------------------------------------------------------------- phase 2
def phase2_jobs(a):
    jobs = []
    for task in a.tasks:
        for s in SEEDS:
            jobs.append((f"{task}-ttc-s{s}", lambda t=task, s=s: ttc_job(t, s, a.ttc_limit)))
    for task in a.h2_tasks:
        for s in SEEDS:
            jobs.append((f"{task}-h2-distill-s{s}", lambda t=task, s=s: h2_job(t, s, "distill", a)))
            jobs.append((f"{task}-h2-extra-s{s}", lambda t=task, s=s: h2_job(t, s, "extra", a)))
    return jobs


def ttc_job(task, seed, limit):
    t, sp = data(task)
    m, _ = load(os.path.join(CKPT, f"{task}-loop_stab-s{seed}.pt"))
    rows = sweep_ttc(m, t, sp, list(t.eval_splits), limit=limit, seed=seed)
    save(f"{task}-ttc-s{seed}", {"kind": "ttc", "tags": {"experiment": "h1", "task": task, "seed": seed},
                                 "rows": rows})


def h2_job(task, seed, arm, a):
    """Both arms continue the same Phase-1 loop_stab checkpoint at a constant LR; the 'extra' arm gets
    exactly the training FLOPs that the 'distill' arm spent (teacher passes included)."""
    base = cfg_for("loop_stab", task, seed)
    ck = os.path.join(CKPT, f"{task}-loop_stab-s{seed}.pt")
    steps = max(1, int(a.h2_steps * a.scale))
    common = dict(init_from=ck, lr=base.lr * 0.3, warmup=0, schedule="constant", out_dir=CKPT,
                  compile=torch.cuda.is_available())
    if arm == "distill":
        cfg = replace(base, name=f"{task}-h2-distill-s{seed}", steps=steps,
                      distill={"deep_mult": 2, "lam_kl": 1.0, "lam_z": 0.1}, **common)
    else:
        other = os.path.join(RESULTS, f"{task}-h2-distill-s{seed}.json")
        with open(other) as f:
            budget = json.load(f)["train_flops"]
        cfg = replace(base, name=f"{task}-h2-extra-s{seed}", steps=10 * steps, flop_budget=budget, **common)
    r, *_ = train(cfg, verbose=True)
    r["kind"], r["tags"] = "train", {"experiment": "h2", "arm": arm, "task": task}
    r["log"] = r["log"][:: max(1, len(r["log"]) // 20)]
    save(cfg.name, r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, required=True)
    ap.add_argument("--tasks", nargs="+", default=["arithmetic", "gol", "maze"])
    ap.add_argument("--all-seed-tasks", nargs="*", default=["arithmetic", "gol"])
    ap.add_argument("--h2-tasks", nargs="+", default=["arithmetic", "gol"])
    ap.add_argument("--h2-steps", type=int, default=300)
    ap.add_argument("--ttc-limit", type=int, default=1000)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply all step counts (CPU smoke: 0.01)")
    ap.add_argument("--only", nargs="*", default=None, help="run only jobs whose name contains one of these")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny datasets (CPU verification only)")
    a = ap.parse_args()
    if a.smoke:
        DATA.update(n_train=2000, n_eval=200, max_batch=64, model=dict(d_model=64, n_layers=2))
    jobs = phase1_jobs(a) if a.phase == 1 else phase2_jobs(a)
    if a.only:
        jobs = [j for j in jobs if any(o in j[0] for o in a.only)]
    if a.dry_run:
        for name, _ in jobs:
            print(name)
        return
    t0 = time.time()
    for name, fn in jobs:
        if os.path.exists(out_path(name)):
            print(f"[skip] {name}", flush=True)
            continue
        print(f"[start] {name} t={time.time() - t0:.0f}s", flush=True)
        try:
            fn()
        except Exception:
            traceback.print_exc()
            print(f"[failed] {name}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"[done] phase {a.phase} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
