# Muse Glimmer 30B vs Qwen4-35B-A3B: coding comparison on Margin's own tasks

Owner request, 2026-12-19: do every task with both local models, store everything, write an article from it.

- `report.md`: generated tables (per task, totals, every run, settings). `results.jsonl`: one row per run (measured from its trace). `bench.jsonl`: speed and recall per setting.
- `tasks.json` and `tasks/*.brief.md`: the ten tasks, start commit and the goal-level brief given to both models.
- `runs/<task>/`: what each model produced (`muse-run1.patch`: Muse's first run against the start commit, including new files; `qwen-final.patch`: Qwen's final committed branch against the same start).
- `traces/`: the margin-cli trace of every run (home folder replaced by `~`).
- `scripts/`: `cmp_run.py` (one run the same way every time), `compare.py` (store and review), `report.py`, `bench.py` and `tune.py` (settings), `export_bench.py` (this folder).

Protocol: same brief text, same start commit, same turn limit (40), `--effort medium`, one clean clone per model; the first run uses the goal-level brief; after a failed run only what the failure showed is added and logged as assistance; the outcome is the coordinator's own re-run of the tests plus planted breaks. Compared branches are not merged.
