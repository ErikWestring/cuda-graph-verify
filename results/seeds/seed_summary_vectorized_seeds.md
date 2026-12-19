# Seed run summary: milestones

Source: `runs/vectorized_seeds_<timestamp>/milestones.csv`. Seeds 101 to 1091 (100 seeds).

- Memorization step: 100 of 100 seeds; mean 800.0, median 800.0, min 800, max 800
- Grok step: 100 of 100 seeds; mean 2592.0, median 2400.0, min 1800, max 5000

Steps are read on the metric grid (every 100 steps here), so seeds that reach a milestone inside one grid window report the same step; identical values mean the same window, not the same instant.
The source CSV is written by `utils/run_vec_seeds.py` under the git-ignored `runs/`; rerun it to reproduce this summary.
