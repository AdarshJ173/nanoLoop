"""Leaderboard verification and the single source of every table/figure in README.md and RESULTS.md.

All numbers are recomputed from leaderboard/results/*.json; nothing is typed by hand.
Win rule (used for every headline comparison): paired per-seed delta d_s over seeds {0,1,2};
WIN iff mean(d) >= threshold AND all d_s > 0 AND mean(d) > 2*std(d).
"""
import glob
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.environ.get("NANOLOOP_RESULTS", os.path.join(ROOT, "leaderboard", "results"))
SCHEMA = os.path.join(ROOT, "leaderboard", "schema.json")
TIERS = {"S": 1e15, "M": 1e16, "L": 1e17}   # max total training FLOPs per run


# ---------------------------------------------------------------- minimal JSON-schema validator
def _validate(obj, sch, path="$"):
    errs = []
    t = sch.get("type")
    types = {"object": dict, "array": list, "string": str, "integer": int, "number": (int, float),
             "boolean": bool}
    if t and not isinstance(obj, types[t]) or (t in ("integer", "number") and isinstance(obj, bool)):
        return [f"{path}: expected {t}"]
    if "enum" in sch and obj not in sch["enum"]:
        errs.append(f"{path}: {obj!r} not in {sch['enum']}")
    if "minimum" in sch and obj < sch["minimum"]:
        errs.append(f"{path}: {obj} < minimum {sch['minimum']}")
    if t == "object":
        for k in sch.get("required", []):
            if k not in obj:
                errs.append(f"{path}: missing '{k}'")
        props = sch.get("properties", {})
        for k, v in obj.items():
            if k in props:
                errs += _validate(v, props[k], f"{path}.{k}")
            elif "additionalProperties" in sch:
                ap = sch["additionalProperties"]
                if ap is False:
                    errs.append(f"{path}: unexpected '{k}'")
                elif isinstance(ap, dict):
                    errs += _validate(v, ap, f"{path}.{k}")
    if t == "array":
        if len(obj) < sch.get("minItems", 0):
            errs.append(f"{path}: needs >= {sch['minItems']} items")
        for i, v in enumerate(obj):
            errs += _validate(v, sch.get("items", {}), f"{path}[{i}]")
    return errs


def verify_submission(path):
    """Schema + benchmark rules. Returns list of error strings (empty = valid)."""
    from .tasks import get_task
    with open(SCHEMA) as f:
        schema = json.load(f)
    with open(path) as f:
        sub = json.load(f)
    errs = _validate(sub, schema)
    if errs:
        return errs
    task = get_task(sub["task"], **sub.get("task_kwargs", {}))
    seeds = sorted(r["seed"] for r in sub["runs"])
    if seeds[:3] != [0, 1, 2] or len(set(seeds)) != len(seeds):
        errs.append("runs must include seeds 0, 1, 2 exactly once each (no cherry-picking)")
    for r in sub["runs"]:
        missing = set(task.eval_splits) - set(r["metrics"])
        if missing:
            errs.append(f"seed {r['seed']}: missing eval splits {sorted(missing)} (report every OOD split)")
        if r["train_flops"] > TIERS[sub["flop_tier"]]:
            errs.append(f"seed {r['seed']}: train_flops {r['train_flops']:.3g} exceeds tier "
                        f"{sub['flop_tier']} cap {TIERS[sub['flop_tier']]:.0e}")
        if r["effective_batch_size"] < r["physical_batch_size"]:
            errs.append(f"seed {r['seed']}: effective batch smaller than physical batch")
    return errs


# ---------------------------------------------------------------- aggregation helpers
def load_results(kind=None, **match):
    out = []
    for p in sorted(glob.glob(os.path.join(RESULTS, "*.json"))):
        with open(p) as f:
            r = json.load(f)
        if kind and r.get("kind", "train") != kind:
            continue
        tags = r.get("tags", {})
        if all(tags.get(k) == v for k, v in match.items()):
            out.append(r)
    return out


def ms(xs):
    xs = list(xs)
    if not xs:
        return "–"
    if len(xs) == 1:
        return f"{xs[0]:.1f}"
    return f"{st.mean(xs):.1f} ± {st.stdev(xs):.1f}"


def verdict(deltas, threshold):
    if len(deltas) < 3:
        return "n/a (<3 seeds)"
    m, s = st.mean(deltas), st.stdev(deltas)
    if m >= threshold and all(d > 0 for d in deltas) and m > 2 * s:
        return "WIN"
    if m <= -threshold and all(d < 0 for d in deltas) and -m > 2 * s:
        return "LOSS"
    return "no clear difference"


def fmt_flops(x):
    from .flops import fmt
    return fmt(x)
