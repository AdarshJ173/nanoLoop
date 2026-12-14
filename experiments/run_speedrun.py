"""Reproducible runner for the full nanoLoop benchmark (Phase 1 baselines + ablations, Phase 2 hypotheses).

Every job writes leaderboard/results/<name>.json as soon as it finishes and is skipped if that file
already exists, so the runner can be killed and resumed at any point without losing GPU work.

    python experiments/run_speedrun.py --phase 1            # core table + stress ablations
    python experiments/run_speedrun.py --phase 2            # TTC showdown + self-distillation kill test
    python experiments/run_speedrun.py --phase 3            # v0.2: 5-seed maze, stabilizer ablation,
                                                            #   deep supervision, H1 on Loop-Naive / DeepSup
    python experiments/run_speedrun.py --phase 1 --dry-run  # list jobs and FLOP estimates only

Phase 3 can be split over parallel queues with --queue A|B|C (see phase3_jobs); --deadline N stops starting
new jobs N seconds after launch so a GPU budget is never overrun.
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


def train_job(cfg, tags, scale=1.0, result_name=None):
    cfg = replace(cfg, out_dir=CKPT, steps=max(1, int(cfg.steps * scale)), compile=torch.cuda.is_available())
    os.makedirs(CKPT, exist_ok=True)
    lock = os.path.join(CKPT, f"{cfg.name}.lock")  # tells other queues this checkpoint is being trained
    open(lock, "w").close()
    try:
        r, *_ = train(cfg, verbose=True)
    finally:
        os.remove(lock)
    r["kind"], r["tags"] = "train", tags
    r["log"] = r["log"][:: max(1, len(r["log"]) // 20)]
    save(result_name or cfg.name, r)


# ------------------------------------------------------------------------------------------- phase 1
def phase1_jobs(a):
    jobs = []
    for task in a.tasks:
        for v in presets.VARIANTS[:4]:  # v0.1 variants; loop_deepsup is a phase-3 model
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


def stability_job(task, variants=("loop_naive", "loop_stab"), name=None, controls=True):
    t, sp = data(task)
    out = {"kind": "stability", "tags": {"experiment": "stability", "task": task}, "runs": {}}
    for v in variants:
        p = wait_ckpt(f"{task}-{v}-s0")
        if p is None:
            continue
        m, _ = load(p)
        tr = stability(m, t, sp, "id", n=256, n_cycles=64)
        acc = {f"cycles_{4 * k}": evaluate(m, t, sp, steps=k, limit=1000) for k in (1, 2, 4, 8, 16)}
        out["runs"][v] = {**tr, "acc_vs_steps": acc}
    if not controls:
        save(name or f"{task}-stability", out)
        return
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


def wait_ckpt(name, timeout=3600, need=False):
    """Checkpoint path for `name`; waits while another queue is training it (lock file), or, with need=True,
    until it appears. None if absent after that."""
    p, lock, t0 = os.path.join(CKPT, f"{name}.pt"), os.path.join(CKPT, f"{name}.lock"), time.time()
    while (os.path.exists(lock) or (need and not os.path.exists(p))) and time.time() - t0 < timeout:
        time.sleep(10)
    return p if os.path.exists(p) else None


def ensure_ckpt(variant, task, seed, scale=1.0, produce=True):
    """Checkpoint for (variant, task, seed). produce=True: retrain it here if missing (as a '-rerun' result
    when the published v0.1 result exists, its pod having taken the checkpoint). produce=False: another
    queue trains it, so wait for it."""
    name = f"{task}-{variant}-s{seed}"
    p = wait_ckpt(name, need=not produce)
    if p is None and not produce:
        raise FileNotFoundError(name)
    if p is None:
        cfg = cfg_for(variant, task, seed)
        if variant == "dense_flop" and cfg.batch > 64:
            cfg = replace(cfg, batch=cfg.batch // 2, accum=cfg.accum * 2)
        if os.path.exists(out_path(name)):  # keep the published result; store the retrain separately
            train_job(cfg, {"experiment": "rerun", "variant": variant, "task": task}, scale, name + "-rerun")
        else:
            train_job(cfg, {"experiment": "core", "variant": variant, "task": task}, scale)
        p = os.path.join(CKPT, f"{name}.pt")
    return p


def ttc_job(task, seed, limit, variant="loop_stab", produce=True):
    t, sp = data(task)
    m, _ = load(ensure_ckpt(variant, task, seed, produce=produce))
    rows = sweep_ttc(m, t, sp, list(t.eval_splits), limit=limit, seed=seed)
    name = f"{task}-ttc-s{seed}" if variant == "loop_stab" else f"{task}-ttc-{variant}-s{seed}"
    save(name, {"kind": "ttc", "tags": {"experiment": "h1", "task": task, "seed": seed, "variant": variant},
                "rows": rows})


def h2_job(task, seed, arm, a, variant="loop_stab"):
    """Both arms continue the same Phase-1 checkpoint at a constant LR; the 'extra' arm gets
    exactly the training FLOPs that the 'distill' arm spent (teacher passes included)."""
    if variant != "loop_stab":
        with open(out_path(f"{task}-h2-gate-{variant}")) as f:
            if not json.load(f)["run_h2"]:
                print(f"[gate] H2 skipped for {task}/{variant}: deeper looping does not match 1x", flush=True)
                return
    base = cfg_for(variant, task, seed)
    ck = ensure_ckpt(variant, task, seed, produce=variant == "loop_stab")
    tag = "h2" if variant == "loop_stab" else f"h2-{variant}"
    steps = max(1, int(a.h2_steps * a.scale))
    common = dict(init_from=ck, lr=base.lr * 0.3, warmup=0, schedule="constant", out_dir=CKPT,
                  compile=torch.cuda.is_available())
    if arm == "distill":
        cfg = replace(base, name=f"{task}-{tag}-distill-s{seed}", steps=steps,
                      distill={"deep_mult": 2, "lam_kl": 1.0, "lam_z": 0.1}, **common)
    else:
        other = os.path.join(RESULTS, f"{task}-{tag}-distill-s{seed}.json")
        with open(other) as f:
            budget = json.load(f)["train_flops"]
        cfg = replace(base, name=f"{task}-{tag}-extra-s{seed}", steps=10 * steps, flop_budget=budget, **common)
    r, *_ = train(cfg, verbose=True)
    r["kind"], r["tags"] = "train", {"experiment": "h2", "arm": arm, "task": task, "variant": variant}
    r["log"] = r["log"][:: max(1, len(r["log"]) // 20)]
    save(cfg.name, r)


# ------------------------------------------------------------------------------------------- phase 3 (v0.2)
def h2_gate_job(task, variant):
    """Run H2 on `variant` only if looping it twice as deep (2T) matches or beats 1T: mean paired delta over
    seeds 0-2 and all eval splits >= -0.5 pts (distilling a deep teacher that is worse is pointless)."""
    t, sp = data(task)
    deltas = {}
    for s in SEEDS:
        m, _ = load(ensure_ckpt(variant, task, s, produce=False))
        a1, a2 = evaluate(m, t, sp, steps=1, limit=1000), evaluate(m, t, sp, steps=2, limit=1000)
        deltas[s] = {k: a2[k] - a1[k] for k in a1}
    mean = sum(v for d in deltas.values() for v in d.values()) / sum(len(d) for d in deltas.values())
    save(f"{task}-h2-gate-{variant}", {"kind": "gate", "tags": {"experiment": "h2_gate", "task": task,
                                                                 "variant": variant},
                                       "deltas_2T_minus_1T": deltas, "mean": mean, "run_h2": mean >= -0.5})


def phase3_jobs(a):
    """v0.2 jobs in priority order, split over three queues that can share one GPU.
    A: the 48-layer dense baselines and Loop-Stabilized maze seeds 3-4, then the DeepSup maze TTC and H2.
    B: every new loop model (maze Loop-Naive seeds 1-4, the GoL stabilizer ablation, Loop-DeepSup).
    C: retrain the Loop-Naive checkpoints the v0.1 pod took with it, then the H1 sweeps on them."""
    A, B, C = [], [], []

    def tr(q, v, task, s, exp="core"):
        cfg = cfg_for(v, task, s)
        if v == "dense_flop" and cfg.batch > 64:
            cfg = replace(cfg, batch=cfg.batch // 2, accum=cfg.accum * 2)
        q.append((cfg.name, lambda c=cfg: train_job(c, {"experiment": exp, "variant": v, "task": task}, a.scale)))

    for s in (3, 4):
        tr(A, "dense_flop", "maze", s)
    for s in (3, 4):
        tr(A, "loop_stab", "maze", s)
    for s in (1, 2, 3, 4):
        tr(B, "loop_naive", "maze", s)
    for v in presets.ABLATIONS:
        tr(B, v, "gol", 0, exp="stab_ablation")
    for task in ("gol", "maze"):
        for s in SEEDS:
            tr(B, "loop_deepsup", task, s)
    for task, seeds in (("gol", SEEDS), ("maze", (0,))):
        for s in seeds:
            C.append((f"{task}-ttc-loop_naive-s{s}", lambda t=task, s=s: ttc_job(t, s, a.ttc_limit, "loop_naive")))
    for s in (1, 2):
        C.append((f"maze-ttc-loop_naive-s{s}", lambda s=s: ttc_job("maze", s, a.ttc_limit, "loop_naive", False)))
    for task in ("gol", "maze"):
        C.append((f"{task}-stability-deepsup", lambda t=task: stability_job(
            t, ("loop_deepsup",), f"{t}-stability-deepsup", controls=False)))
    for s in SEEDS:
        C.append((f"gol-ttc-loop_deepsup-s{s}", lambda s=s: ttc_job("gol", s, a.ttc_limit, "loop_deepsup", False)))
        A.append((f"maze-ttc-loop_deepsup-s{s}", lambda s=s: ttc_job("maze", s, a.ttc_limit, "loop_deepsup", False)))
    A.append(("gol-h2-gate-loop_deepsup", lambda: h2_gate_job("gol", "loop_deepsup")))
    for s in SEEDS:
        for arm in ("distill", "extra"):
            A.append((f"gol-h2-loop_deepsup-{arm}-s{s}", lambda s=s, arm=arm: h2_job("gol", s, arm, a, "loop_deepsup")))
    return {"A": A, "B": B, "C": C}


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
    ap.add_argument("--queue", choices=["A", "B", "C"], default=None, help="phase 3: run one queue only")
    ap.add_argument("--deadline", type=float, default=0, help="start no new job after this many seconds")
    ap.add_argument("--smoke", action="store_true", help="tiny datasets (CPU verification only)")
    a = ap.parse_args()
    if a.smoke:
        DATA.update(n_train=2000, n_eval=200, max_batch=64, model=dict(d_model=64, n_layers=2))
    if a.phase == 3:
        q = phase3_jobs(a)
        jobs = q["B"] + q["A"] + q["C"] if a.queue is None else q[a.queue]  # B first: A and C wait on it
    else:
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
        if a.deadline and time.time() - t0 > a.deadline:
            print(f"[deadline] not starting {name}", flush=True)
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
