# utils

Command-line tools you run yourself. Run them from the repo root with `uv run python`.
Runs write to `runs/` (git-ignored, see `runs/README.md`).

## Train many seeds on one trainer

```bash
export CUDA_VISIBLE_DEVICES=0 ALLOW_BUSY_GPU=1   # pin your GPU; allow a busy one
uv run python utils/run_vec_seeds.py --trainer vectorized --config configs/nanda-113.toml \
    --seeds 100 --steps 10000 --batch 16
uv run python utils/run_vec_seeds.py --trainer cudagraph  --config configs/nanda-113.toml \
    --seeds 100 --steps 10000 --batch 1
```

- `--trainer`: `vectorized` (many seeds in one graph), `cudagraph` (one seed per run), `eager_gpu`, `cpu`.
- `--batch`: seeds trained in parallel; use 1 for every trainer except `vectorized`.
- `--config`: a TOML file from `configs/`; every setting (model, optimizer, seeds, steps) lives there.

Output: `runs/<trainer>_seeds_<stamp>/` with `milestones.csv`, `run.log`, `config.toml`, `seed_<n>.npz`.

## Compare the trainers

| Tool | What it does |
|---|---|
| `run_matrix.py` | runs every trainer pair and writes `runs/matrix_<stamp>/report.md`; copy that file to `results/s4_pair_matrix/report.md` to update the shipped matrix |
| `render_matrix_svg.py <run-dir>` | draws the matrix as `docs/img/trainer_matrix.svg` |
| `render_validation_chain_svg.py` | draws the validation chain as `docs/img/validation_chain.svg` |
| `summarize_seeds.py <milestones.csv>` | median and range of memorize and grok steps, into `results/seeds/` |
| `cgeval bench <trainer>` | seed-steps per second of one trainer against eager (a command, not a script); `--full` runs 10 000 steps |
| `margins_numbers.py` | prints every number in `docs/theory/margins.md` |
| `measure_exp_log_ulp.py` | measures the exp and log error in ULPs behind `MarginPolicy.exp_log_ulp` |
