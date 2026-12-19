# runs/

One directory per run, holding **everything that run produced**, so a run can be reviewed,
summarized or deleted as a unit. This README is the only tracked file here; run directories are
git-ignored (they hold weights).

## Name

`<runner>_seeds_<timestamp>/`, for example `cudagraph_seeds_<timestamp>/`.

- `<runner>`: the trainer that trained (`cpu`, `eager_gpu`, `cudagraph`, `vectorized`), or the
  script's own name for a stage run (`certify`, `matrix`).
- `<timestamp>`: local start time, `YYYYMMDDTHHMMSS`. Never reused, never edited afterwards.

## Contents of a seed run (`utils/run_vec_seeds.py`)

| File | What it holds |
| --- | --- |
| `run.log` | Every log line of the run: batches, wall time, capture time, per-seed milestones. |
| `milestones.csv` | Per seed: `seed`, `memorization_step`, `grok_step` (empty = never reached), `batch`, `batch_wall_s`. Rewritten after every batch. |
| `config.toml` | Verbatim copy of the config the run used (spike multiplier, optimizer, steps are in the log). |
| `seed_<n>.npz` | Per seed: final weights (`param.*`), AdamW moments (`adam_m.*`, `adam_v.*`), `final_step`, and the metric rows the GPU offloaded (`metric_steps`, `metric_values[row, column]`, `metric_columns`). |

Every data file the run creates belongs in this directory: nothing about a run lives in `logs/`
or `/tmp`. A run that stops early keeps the batches it finished.

## Rules

- Write only inside your own run directory; never overwrite another run's.
- Summaries and reports built from a run go to `results/seeds/` and cite the directory name.
- Size: about one compressed model per seed; check `du -sh runs/*` before a 96-seed run.
