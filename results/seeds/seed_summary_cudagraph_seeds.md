# Seed run summary: milestones

Source: `runs/cudagraph_seeds_<timestamp>/milestones.csv`. Seeds 101 to 1091 (100 seeds).

- Memorization step: 100 of 100 seeds; mean 700.0, median 700.0, min 700, max 700
- Grok step: 100 of 100 seeds; mean 2526.0, median 2350.0, min 1600, max 4600

Steps are read on the metric grid (every 100 steps here), so seeds that reach a milestone inside one grid window report the same step; identical values mean the same window, not the same instant.
The source CSV is written by `utils/run_vec_seeds.py` under the git-ignored `runs/`; rerun it to reproduce this summary.
