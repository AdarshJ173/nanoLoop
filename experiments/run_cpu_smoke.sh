#!/usr/bin/env bash
# End-to-end CPU verification (~2 min): unit tests + a 1%-scale run of both benchmark phases + report.
set -euo pipefail
cd "$(dirname "$0")/.."
export NANOLOOP_CACHE=${NANOLOOP_CACHE:-/tmp/nanoloop-cache}
SMOKE=$(mktemp -d)
[ "${SKIP_PYTEST:-0}" = 1 ] || python -m pytest -q
# tiny end-to-end pass of the real runner (results go to a temp dir, never into leaderboard/results)
NANOLOOP_RESULTS="$SMOKE/results" NANOLOOP_CKPT="$SMOKE/runs" python experiments/run_speedrun.py --phase 1 \
  --scale 0.01 --tasks arithmetic --all-seed-tasks --only arithmetic-loop_stab-s0 arithmetic-dense_flop-s0 \
  arithmetic-stability --smoke
NANOLOOP_RESULTS="$SMOKE/results" NANOLOOP_CKPT="$SMOKE/runs" python experiments/run_speedrun.py --phase 2 \
  --scale 0.01 --tasks arithmetic --h2-tasks arithmetic --only arithmetic-ttc-s0 arithmetic-h2-distill-s0 arithmetic-h2-extra-s0 --ttc-limit 64 --smoke
nanoloop verify-submission leaderboard/example_submission.json
python - "$SMOKE/results" <<'PY'
import json, os, sys
d = sys.argv[1]
names = sorted(os.listdir(d))
print("smoke results:", names)
for n in names:
    r = json.load(open(os.path.join(d, n)))
    if r.get("kind") == "train":
        for k in ("params", "train_flops", "inference_flops_per_sample", "wall_sec", "physical_batch_size",
                  "effective_batch_size"):
            assert k in r, (n, k)
d1 = json.load(open(os.path.join(d, "arithmetic-h2-distill-s0.json")))
d2 = json.load(open(os.path.join(d, "arithmetic-h2-extra-s0.json")))
a, b = d1["train_flops_this_run"], d2["train_flops_this_run"]
assert abs(a - b) / a < 0.05, ("H2 arms not FLOP-matched", a, b)
print(f"H2 FLOP match: distill {a:.3e} vs extra {b:.3e}")
PY
echo "CPU smoke OK ($SMOKE)"
