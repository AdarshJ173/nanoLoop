# Contributing

nanoLoop stays small on purpose. Before opening a pull request:

1. `pip install -e ".[dev]" && pytest -q` passes (about a minute on a laptop CPU).
2. `bash experiments/run_cpu_smoke.sh` passes if you touched training, evaluation or the experiment runner.
3. `nanoloop report` leaves `RESULTS.md` and `README.md` unchanged unless you added results.
4. `nanoloop/model.py` stays under 350 lines and the only runtime dependencies stay `torch` and `numpy`.

Guidelines:

- New update rules: start from `examples/custom_loop_cell.py`, add a test, and report results with three seeds against Dense-FLOPMatched.
- New tasks: subclass `nanoloop.tasks.Task`, decide split membership by hash so it is disjoint by construction, and add oracle, disjointness and determinism tests like those in `tests/test_tasks.py`.
- Negative results are welcome and get the same space as positive ones.
- One change per pull request, with a short note on what you measured.
