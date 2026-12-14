"""nanoloop train | eval | sweep-ttc | bench | verify-submission | plot | report"""
import argparse
import json
import os
import subprocess
import sys
from dataclasses import replace


def cmd_train(a):
    from . import presets
    from .train import train
    cfg = presets.train_config(a.variant, a.task, a.seed)
    over = {k: v for k, v in dict(steps=a.steps, batch=a.batch, accum=a.accum, lr=a.lr, out_dir=a.out,
                                  init_from=a.init_from, flop_budget=a.flop_budget, n_train=a.n_train, n_eval=a.n_eval,
                                  compile=a.compile).items() if v is not None}
    if a.distill:
        over["distill"] = json.loads(a.distill)
    cfg = replace(cfg, **over)
    if a.model:
        cfg = replace(cfg, model={**cfg.model, **json.loads(a.model)})
    if a.name:
        cfg = replace(cfg, name=a.name)
    r, *_ = train(cfg, device=a.device)
    print(json.dumps({k: r[k] for k in ("name", "params", "train_flops", "inference_flops_per_sample",
                                        "wall_sec", "metrics")}, indent=1))


def _load_task(ckpt_info, n_eval):
    from .tasks import get_task
    tc = ckpt_info["train_config"]
    t = get_task(tc["task"], **tc["task_kwargs"])
    return t, t.splits(tc["n_train"], n_eval)


def cmd_eval(a):
    from .eval import evaluate
    from .train import load
    m, ck = load(a.ckpt, a.device)
    t, sp = _load_task(ck, a.n_eval)
    print(json.dumps(evaluate(m, t, sp, steps=a.steps, limit=a.limit), indent=1))


def cmd_sweep(a):
    from .eval import sweep_ttc
    from .train import load
    m, ck = load(a.ckpt, a.device)
    t, sp = _load_task(ck, a.n_eval)
    rows = sweep_ttc(m, t, sp, a.splits or list(t.eval_splits), methods=a.methods, mults=a.mults,
                     limit=a.limit)
    for r in rows:
        print(f"{r['split']:>10} {r['method']:>12} x{r['mult']:<2} acc={r['acc']:6.2f} "
              f"flops/base={r['flops_ratio']:.2f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"kind": "ttc", "rows": rows}, f, indent=1)


def cmd_bench(a):
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments",
                          "run_speedrun.py")
    sys.exit(subprocess.call([sys.executable, script, *a.args]))


def cmd_verify(a):
    from .report import verify_submission
    errs = verify_submission(a.file)
    if errs:
        print("INVALID:\n  " + "\n  ".join(errs))
        sys.exit(1)
    print(f"OK: {a.file} is a valid nanoLoop leaderboard submission")


def cmd_report(a):
    from .make_report import main
    main()


def main(argv=None):
    from .search import METHODS
    ap = argparse.ArgumentParser(prog="nanoloop")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--task", default="arithmetic", choices=["arithmetic", "gol", "maze", "sudoku"])
    p.add_argument("--variant", default="loop_stab",
                   choices=["dense_param", "dense_flop", "loop_naive", "loop_stab"])
    p.add_argument("--seed", type=int, default=0)
    for k, t in [("steps", int), ("batch", int), ("accum", int), ("lr", float), ("flop_budget", float),
                 ("n_train", int), ("n_eval", int)]:
        p.add_argument(f"--{k.replace('_', '-')}", type=t, default=None)
    p.add_argument("--model", help='JSON overrides of ModelConfig, e.g. \'{"d_model":128}\'')
    p.add_argument("--distill", help='e.g. \'{"deep_mult":2,"lam_kl":1.0,"lam_z":0.1}\'')
    p.add_argument("--init-from", default=None)
    p.add_argument("--compile", action="store_true", default=None)
    p.add_argument("--name", default=None)
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default=None)
    p.set_defaults(fn=cmd_train)
    for name, fn in (("eval", cmd_eval), ("sweep-ttc", cmd_sweep)):
        p = sub.add_parser(name)
        p.add_argument("ckpt")
        p.add_argument("--n-eval", type=int, default=2000)
        p.add_argument("--limit", type=int, default=1000)
        p.add_argument("--device", default=None)
        if name == "eval":
            p.add_argument("--steps", type=int, default=None, help="ACT steps at test time")
        else:
            p.add_argument("--splits", nargs="*")
            p.add_argument("--methods", nargs="*", default=list(METHODS))
            p.add_argument("--mults", nargs="*", type=int, default=[1, 2, 4, 8])
            p.add_argument("--out")
        p.set_defaults(fn=fn)
    p = sub.add_parser("bench", help="run experiments/run_speedrun.py with the given args")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_bench)
    p = sub.add_parser("verify-submission")
    p.add_argument("file")
    p.set_defaults(fn=cmd_verify)
    for name in ("plot", "report"):
        p = sub.add_parser(name, help="regenerate RESULTS.md, README tables and figures from results JSON")
        p.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
