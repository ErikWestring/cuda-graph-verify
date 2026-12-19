# Add your own trainer

Five steps, no edit of `src/cgeval`:

All commands run from the repo root.

1. Copy `examples/custom_backend/template.py` to `my_trainer.py` and rename `MyBackend` (easiest: wrap the shipped
   `cgeval.adapters.backends.eager.EagerBackend`, as `my_cudagraph_trainer.py` does).
2. Implement `capabilities`, `train` and `step_from`; each docstring names the requirement it serves.
3. Run `MY_TRAINER_CPU=1 uv run cgeval check-backend my_trainer:MyBackend` until every line says PASS
   (add `--json` for CI). For a CUDA trainer, drop the prefix and add `--device cuda`.
4. Grade it against the references: `MY_TRAINER_CPU=1 uv run cgeval certify --cpu --trainer my_trainer:MyBackend --config examples/custom_backend/smoke.toml` (the default config is the hours-long p=113 run).
5. Optional: register it by name with the `cgeval.backends` entry point (see `pyproject.toml` here),
   then use `--trainer my_cuda_graph_trainer` and see it in `cgeval backends`.

`my_cudagraph_trainer.py` is a working trainer: the shipped CUDA-graph trainer on a GPU, the shipped
eager one on a CPU. `test_custom_backend.py` runs the contract kit on it with
`cgeval.testing.BackendContract`; copy that test for your own trainer.
