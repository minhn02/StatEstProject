# Student test harness -- Python

Files:

* `student_estimator.py` -- estimator template. Rename it to `<id>_estimator.py` (your UT EID, e.g. `abc1234_estimator.py`) and fill in `estimate`.
* `run_harness.py`       -- the harness. Do not edit.
* `scenarios/`           -- example scenarios. See `SCENARIOS.md` to write your own.

Requires Python 3 with `numpy` (`pip install numpy`).

Run (from this folder):

    python run_harness.py                                    # every scenario in scenarios/
    python run_harness.py scenarios/default.json             # one scenario
    python run_harness.py scenarios/default.json --trials 20 # 20 seeds
    python run_harness.py scenarios/default.json --verbose   # per-step true vs estimated state
    python run_harness.py scenarios/default.json --plot      # figure: map + errors vs time (needs matplotlib)
    python run_harness.py --plot-dir plots                   # save a PNG per scenario instead
    python run_harness.py --student path/to/abc1234_estimator.py

The exit code is 0 only if every trial of every scenario reached the goal.

By default `run_harness.py` uses the one `*_estimator.py` in the current folder (the
unrenamed template is ignored).

Keep your whole estimator in the one file: it is loaded directly and its folder
is not added to the import path, so `import my_other_module` will fail.
