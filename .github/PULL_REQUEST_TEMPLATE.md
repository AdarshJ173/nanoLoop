**What this changes**

**How it was checked**
- [ ] `pytest -q` passes
- [ ] `bash experiments/run_cpu_smoke.sh` passes (if training, eval or the runner changed)
- [ ] `nanoloop report` output committed (if results changed)
- [ ] New results use seeds 0, 1, 2 and log params, train FLOPs and inference FLOPs
