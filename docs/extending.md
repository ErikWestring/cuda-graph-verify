# Adding your own trainer

How to run your own trainer through the eval. It's one class that implements one port. No file
under `src/cgeval` changes. The model and task are fixed (see
[Limitations](../README.md#limitations)): what you bring is a different
way to run the same training step.

## Quickstart

From a clean clone:

```sh
uv sync --locked
cp examples/custom_backend/my_cudagraph_trainer.py my_trainer.py   # a working trainer to start from
uv run cgeval check-backend my_trainer:MyCudaGraphTrainer --device cuda   # R1-R9; no GPU: drop --device, prefix MY_TRAINER_CPU=1
MY_TRAINER_CPU=1 uv run cgeval certify --cpu --trainer my_trainer:MyCudaGraphTrainer \
  --config examples/custom_backend/smoke.toml --out runs/my-trainer
```

`my_cudagraph_trainer.py` wraps the shipped `cgeval.adapters.backends.eager.EagerBackend` (the shipped
CUDA-graph trainer on a GPU): replace what it delegates to with your trainer and rename the class.
For a blank skeleton with the three methods to fill in, copy `examples/custom_backend/template.py`
instead; it fails `check-backend` until you do. `certify --cpu` needs
the CPU trainer, hence `MY_TRAINER_CPU=1` (see [Choosing trainers](#choosing-trainers)). `check-backend`
and `--stage S4` check single steps only, never your `train()` loop. The default config is the full p=113 run,
which takes hours on a CPU. `smoke.toml` is the same model for 5 steps and finishes in under a minute.
`check-backend` exits 0 when every requirement passes, 1 when any fails and 2 on bad usage;
`--json` prints the results for CI. In reports a `module:Class` trainer appears under the snake_case
class name (`MyCudaGraphTrainer` is `my_cuda_graph_trainer`). A worked, runnable trainer is in
[examples/custom_backend/](../examples/custom_backend/README.md).

## The port contract

A `TrainerBackend` ([src/cgeval/core/ports.py](../src/cgeval/core/ports.py)) is built once from
`(name, spec, split_seed)` and has a `name` plus three methods:

- `capabilities()` returns `Capabilities` (from `cgeval.core.ports`, with `Role`): an
  `ArithmeticKey(impl, device, matmul)` (from `cgeval.core.arithmetic`, with `Impl` and `Device`)
  naming your arithmetic, a `Role`, `n_seeds_max >= 1` and `host_sync_every_k` (`None` = a host
  sync every step). The fields are `arithmetic` (that key; `RunResult` calls it `key`), `role`,
  `n_seeds_max` and `host_sync_every_k`. `MetricWindow`, `RunResult`, `StepProbe` and `TrainState`
  are also in `cgeval.core.ports`.
- Declare `Role.UNDER_TEST` for a trainer you want certified. `REFERENCE` and `COMPARATOR` are for
  the shipped trainers: stages pick the `REFERENCE` trainer on your device as the oracle to compare
  against, and `COMPARATOR` trainers take part in the bitwise S3 comparison. `Impl` is a closed enum
  (`ORACLE`, `ORACLE_GRAPH_CAPTURE`, `FASTMATH`, `ORACLE_FUSED_ADAMW`, `INDUCTOR_MAX_AUTOTUNE`,
  `INDUCTOR_REDUCE_OVERHEAD`): pick the member closest to your arithmetic, `ORACLE` when you
  compute exactly as the eager trainer does.
- `train(seeds, sink)` trains every seed for `spec.n_steps`, streams `MetricWindow`s to the sink
  and returns a `RunResult` whose `backend`, `seeds`, `key` and `spec_digest` match the request.
- `step_from(state)` runs exactly one step from a `TrainState` and returns a `StepProbe`.
  `state.params` holds the oracle model's parameters by name; `adam_m` and `adam_v` hold one
  AdamW moment tensor per parameter. The step is deterministic: the same state gives bitwise
  equal results. `check-backend` and `certify` S4 both run it twice and compare.

The contract kit (`cgeval.contract`) turns this into nine numbered requirements:

| Id | Requirement |
| --- | --- |
| R1 | the backend carries a valid `BackendName` |
| R2 | `capabilities()` is consistent (role, device, `n_seeds_max`) |
| R3 | step parameters match the oracle model's keys, shapes and dtypes |
| R4 | AdamW moments exist for every parameter |
| R5 | `step_from` is deterministic (bitwise equal twice) |
| R6 | `step_from` is within the S4 float64 margin |
| R7 | `train()` streams `MetricWindow`s for the requested seeds |
| R8 | `RunResult` backend, seeds, key and spec digest match |
| R9 | `host_sync_every_k` is a valid declaration |

In pytest, subclass `cgeval.testing.BackendContract` and set `factory`; you get one test per
requirement.

## Registering a trainer

From the command line, pass `module:Class`, or declare an entry point in your package so
`cgeval backends` lists it and `--trainer my_trainer` finds it. `register_backend("my_trainer",
factory)` works only inside your own Python program: the command line never imports your code for it.

```toml
[build-system]
requires = ["setuptools>=69"]
build-backend = "setuptools.build_meta"
```

and, in the same `pyproject.toml`:

```toml
[project.entry-points."cgeval.backends"]
my_trainer = "my_package.trainer:MyBackend"
```

## Choosing trainers

`--trainer` is repeatable and takes a name from `cgeval backends` or a `module:Class`. The reference
trainers always run, so your trainer is graded against them. `--stage S4` runs the one-step stage only; on the GPU the full p=113
setup walks the CPU reference for over an hour, so try a trainer first with
`--config examples/custom_backend/smoke.toml` (the same model for 5 steps, under a minute). Without `--config`, `--cpu` runs S1
to S4 at p=113, which takes hours. To keep the choice in the config, add
`trainers = ["my_trainer:MyBackend"]` to its `[run]` table; `--trainer` on the command line overrides it,
and an unknown name fails with the list of available trainers.

## Checking parity

Parity means two runs match bit for bit; S3 is the stage that checks it.

```sh
MY_TRAINER_CPU=1 uv run cgeval certify --cpu --trainer my_trainer:MyCudaGraphTrainer --stage S3 \
  --config examples/custom_backend/smoke.toml --out runs/my-parity   # GPU: --gpu --no-clock-lock
```

The result is the "Bit-parity matrix" in `runs/my-parity/report.md`; 0 ULP means identical.

- **Your trainer against its own rerun**, always. This catches nondeterminism. It does not catch a
  fault that repeats, such as a frozen learning rate.
- **Your trainer against a shipped one**, only when both declare the same `ArithmeticKey`
  (`impl`, `device`, `matmul`). This is what catches a repeatable fault in `train()`.

| To match | Declare `impl` | Device |
| --- | --- | --- |
| `cpu`, `eager_gpu` | `Impl.ORACLE` | CPU or CUDA |
| `cudagraph`, `cudagraph_async` | `Impl.ORACLE_GRAPH_CAPTURE` | CUDA |
| `vectorized` | `Impl.FASTMATH` | CUDA |

Only `cpu` and `eager_gpu` run on their own. Name the others to run them next to yours, for example
`--trainer cudagraph --trainer my_trainer:MyCudaGraphTrainer` for the copied example on a GPU.

Declare the key your step should reproduce. If no shipped trainer shares your arithmetic, S3 only
compares you with yourself and S4 checks `step_from`, so nothing checks the `train()` loop against a
known-good one. For a longer parity run, copy `smoke.toml` and raise `n_steps`.

## Timing it

`cgeval bench` times your trainer against an eager baseline and prints one verdict line. It is
for a quick speed read while you work; it skips the S0 preflight and every parity stage.

```sh
export CUDA_VISIBLE_DEVICES=0 ALLOW_BUSY_GPU=1   # pin the 4090; allow a GPU that is busy
uv run cgeval bench my_trainer:MyCudaGraphTrainer
```

```text
minimal_cuda_graph: 1.03x eager_gpu end to end, 1.10x stepping only, noise 1.00 (OK)

trainer                end to end  stepping only  (seed-steps/s)
minimal_cuda_graph            283            304
eager_gpu                     276            276

A speed guide, not a certificate. To certify: cgeval certify --cpu|--gpu --trainer minimal_cuda_graph
```

- **End to end** counts everything a run costs, graph capture and warm-up included. **Stepping
  only** leaves the capture out and times the steps alone. A trainer that captures once looks
  better on the second number and on longer runs (`--steps`, or `--full` for 10 000 steps).
- **Noise** is the A/A check: the baseline is timed against itself, and the ratio of its slowest to
  its fastest round is the noise. Above 1.25 the verdict line says `NOISY` instead of a speedup,
  because a machine that varies that much against itself cannot show a real gain; rerun on an
  idle GPU.
- **A guide, not a certificate.** A fast trainer that computes the wrong thing is not a result.
  Only `certify` says whether your step matches the references; a speedup is quoted only next to
  a green certify run.
- On a machine with no GPU the baseline is the CPU trainer; pass `--baseline` to pick another.

## Reading a FAIL

`check-backend` prints the requirement id and the reason, for example
`R3 FAIL step parameters match ...: parameter keys differ from the oracle model`. In a `certify`
run a failed trainer shows its stage and tensor in the report; S4 compares your one step with the
float64 reference inside a derived margin, so a FAIL there names the tensor that left it.
