# Your CUDA graph trainer is fast. Is it correct?

<p align="center">
  <a href="https://github.com/ErikWestring/cuda-graph-verify/actions/workflows/ci.yml"><img src="https://github.com/ErikWestring/cuda-graph-verify/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT">
  <img src="https://img.shields.io/badge/python-3.12-blue" alt="Python 3.12">
</p>

**`cgeval` verifies that your fast CUDA-graph training step is still correct.**
It compares the step with plain PyTorch and tells you what broke.
For engineers speeding up PyTorch training with CUDA graphs.

A worked example to adapt: one task (a small modular-addition transformer), single steps, not full
training runs. You can [plug in your own training step](#add-your-own-cuda-code).

<p align="center"><img src="assets/hero.svg" alt="Your fast trainer goes through three checks; a timed run measured 7.4x eager GPU for 32 models per graph" width="820"></p>

**32 models train at once: [7.4x eager GPU](results/speed/vectorized_fp32_32_seeds_10000_steps.md), both FP32.**

A frozen learning rate or a stale batch still draws a beautiful loss curve. So we **planted 31 bugs** on purpose:
20 in our own trainers and 11 in single operations.

> ### 🎯 All 31 bugs caught.

**How:** CPU → eager GPU → CUDA graph → 32 models in one graph, each verified against the one before,
in fp32.

## Quickstart

No GPU needed:

```sh
uv sync --locked
uv run cgeval certify --cpu --config examples/custom_backend/smoke.toml   # every check, 5 steps, under a minute
uv run cgeval demo-canary    # plant known bugs and show which check catches each
```

On an RTX 4090,
`uv run cgeval certify --gpu --no-clock-lock --waive gpu_exclusive --config configs/nanda-113.toml`
runs every check on every shipped trainer at p=113 (over an hour).

## See it catch bugs

<!-- source: results/demo/stale_batch.ansi (scripts/demo_catch_bug.sh, real output of 10-step runs) -->
<!-- generated: uv run python utils/render_gifs.py -->
<table>
<tr>
<td width="42%" valign="top">

**Caught live on a GPU**

- ❌ stale batch
- ❌ frozen learning rate
- ❌ overwritten log buffer
- ❌ CPU stall from `.item()`
- ✅ correct code: reruns identical to the bit

</td>
<td width="58%" valign="top">
<img src="assets/catch_bug.gif" alt="Terminal recording: eager and CUDA graph trainers rerun identically, then four planted bugs are caught: new data loaded wrongly, frozen learning rate, reused log buffer, host sync in the loop" width="100%">
</td>
</tr>
</table>

**How a trainer is checked:**

Plain PyTorch on the CPU is the reference. Each faster trainer is compared with the one before it, so
a changed result points to the step that caused it.

1. **Bit-identical reruns** (`S3_BIT_EXACT`). Same seed, same weights to the last bit; the two
   CUDA-graph versions are checked against each other. Changing one model's seed leaves the others in
   the graph untouched.
2. **GPU arithmetic** (`S2_PER_OP`). Matmul, softmax and AdamW stay inside bounds from floating-point
   error analysis ([derivation](docs/theory/margins.md), [code](src/cgeval/core/numerics/margins.py)).
3. **One step against the reference** (`S4_ONE_STEP_FP64`). Catches a learning rate 10% too high,
   which passes every per-op check. A 1% error in weight decay, eps or beta still passes
   ([measured](docs/method/parity_and_similarity_runs.md#what-the-s4-limit-catches)).
4. **The checks are tested.** All [31 planted bugs](src/cgeval/core/planted_bugs.py) (14 in the
   many-model trainer) fail a check against a known-good copy ([limits](#limitations)).

## Add your own CUDA code

Implement one interface, `TrainerBackend`, without editing this repo. The model and task are fixed.

1. **Wrap your step in a class** with `capabilities()` (device, dtype, fast math, seeds per run),
   `train(seeds, sink)` (train and stream metrics) and `step_from(state)` (one step from given weights
   and AdamW moments).
2. **Keep the reference model and optimizer:** same parameter names, shapes, dtypes and moments.
3. **Make `step_from` deterministic.**

```sh
cp examples/minimal_eager_gpu/trainer.py my_trainer.py                  # put your step at "# <- your step here"
uv run cgeval check-backend my_trainer:MinimalEagerGpu --device cuda   # the interface contract, nine PASS/FAIL lines
uv run cgeval certify --gpu --trainer my_trainer:MinimalEagerGpu \
  --config examples/custom_backend/smoke.toml --no-clock-lock          # the checks, 5 steps, under a minute
uv run cgeval bench my_trainer:MinimalEagerGpu                         # speed, once it passes
```

A failure names the check and the tensor ([reading a failure](docs/extending.md#reading-a-fail)).
Without a GPU, start from `examples/custom_backend/my_cudagraph_trainer.py`, drop `--device cuda` and
use `certify --cpu`.

Reusable parts: [interface](src/cgeval/core/ports.py), [contract kit](src/cgeval/contract.py),
[references](src/cgeval/adapters/backends/), [error bounds](src/cgeval/core/numerics/),
[planted bugs](src/cgeval/core/planted_bugs.py).
Guides: [add your trainer](docs/guides/add-your-trainer.md), [extending](docs/extending.md),
[CUDA graph failure modes](docs/cuda_graph_failure_modes.md), [speed-up ideas](docs/speedup_ideas.md).

## Results: RTX 4090, modular addition p=113

A small transformer (d_model 128, 4 heads) learns (a + b) mod 113 from 30% of the pairs ("grokking",
Nanda et al.). Two CUDA-graph trainers: one model per graph, and many models (one per seed) in one: 8 in the
certified run, 32 in the speed run.
[Run details](docs/validation/README.md#run-details-and-caveats).

**1. Bit-identical reruns:** every trainer passed, with no coupling between models in a graph.

<!-- source: results/nanda-113/verdicts.json stage 3 (max_ulp, lane_coupling); results/kill_matrix.json vec_bit_flip -->

**2. One step matches the reference.** Each difference is shown as a share of the allowed limit, so
1.0 or less passes. The largest was 0.84 ([report](results/nanda-113/report.md)).

<!-- source: results/s4_pair_matrix/report.md (10-step run, 8 probe seeds), "S4 pair matrix, err/bound": eager_gpu-cpu 0.291, cudagraph-eager_gpu 0.0129, vectorized-cudagraph 0.283 -->
<!-- generated: uv run python utils/render_bars_svg.py (reads results/s4_pair_matrix/report.md) -->
<p align="center"><img src="assets/one_step.svg" alt="Ladder from the CPU reference down to eager GPU, CUDA graph and 32 models at once; each step matches the one above, with one-step error 0.291, 0.0129 and 0.283 of the allowed limit 1.0" width="720"></p>

Every pair: [full matrix](results/s4_pair_matrix/report.md).

**3. All 31 planted bugs caught,** by wide margins: the 11 per-op catches exceed the allowed error
more than 800 times, and a learning rate off by 10% is 16.2 times over the one-step bound.

<!-- source: README kill-matrix block below / results/kill_matrix.json: 31 killed -->
<!-- margins: results/kill_matrix.json detail, 11 rows "x the op margin" (smallest 838.8); lr_off_by_10pct 16.2 -->

<details><summary>All 31 bugs broken in on purpose and the first check that fails</summary>

<!-- kill-matrix:begin -->
| bug, broken in on purpose | check that grades it | status |
| --- | --- | --- |
| `noise_on_cpu_rerun` | S1_AA_CALIBRATE | killed |
| `no_weight_decay` | S2_PER_OP | killed |
| `wrong_beta2` | S2_PER_OP | killed |
| `one_seed_wd_multiplier` | S2_PER_OP | killed |
| `stale_step_counter` | S2_PER_OP | killed |
| `bias_correction_off_by_one` | S2_PER_OP | killed |
| `missing_inv_sqrt_d_head` | S2_PER_OP | killed |
| `mask_off_by_one` | S2_PER_OP | killed |
| `head_transposed_w_o` | S2_PER_OP | killed |
| `single_async_buffer` | S3_BIT_EXACT | killed |
| `capture_time_constant_lr` | S3_BIT_EXACT | killed |
| `stale_input_pointer` | S3_BIT_EXACT | killed |
| `item_in_window` | S3_BIT_EXACT | killed |
| `adamw_eps_1e7` | S2_PER_OP | killed |
| `wd_off_after_5k` | S2_PER_OP | killed |
| `attn_scale_uses_d_model` | S2_PER_OP | killed |
| `lr_off_by_10pct` | S4_ONE_STEP_FP64 | killed |
| `vec_grads_not_reset` | S3_BIT_EXACT | killed |
| `vec_cross_seed_leak` | S3_BIT_EXACT | killed |
| `vec_frozen_lr` | S3_BIT_EXACT | killed |
| `vec_stale_input_pointer` | S3_BIT_EXACT | killed |
| `vec_host_sync_in_window` | S3_BIT_EXACT | killed |
| `vec_rng_baked` | S3_BIT_EXACT | killed |
| `vec_tf32_on` | S3_BIT_EXACT | killed |
| `vec_tf32_matmul_and_cudnn` | S3_BIT_EXACT | killed |
| `vec_bf16_autocast` | S3_BIT_EXACT | killed |
| `vec_fp16_autocast` | S3_BIT_EXACT | killed |
| `vec_fastmath_matmul` | S3_BIT_EXACT | killed |
| `vec_near_threshold_math` | S3_BIT_EXACT | killed |
| `vec_bit_flip` | S3_BIT_EXACT | killed |
| `vec_label_misaligned` | S3_BIT_EXACT | killed |
<!-- kill-matrix:end -->

The late weight-decay switch-off is explained in
[the method note](docs/method/parity_and_similarity_runs.md).

</details>

**4. Speed.** 32 models in one graph in fp32 run 1,872 seed-steps/s
([run](results/speed/vectorized_fp32_32_seeds_10000_steps.md)), 7.4x eager GPU in fp32 at 252
([run](results/speed/paired_bench_2000_steps.md)).

Details: [profiles](results/profile/),
[caveats](docs/validation/README.md#run-details-and-caveats).

**5. Cost on the 4090.** A quick check takes under a minute per GPU trainer, and 1.5 minutes for the
CPU reference.

<!-- source: results/s4_pair_matrix/report.md stage times: eager 5.7+49.8, cudagraph 4.7+39.7, vectorized 9.7+39.4, cpu 47.9+48.0 s -->
<!-- source: results/nanda-113/results.json verdicts duration_s: total 3645 s, cpu S3+S4 2005 s -->

## CUDA graph mistakes these checks catch

A graph replays what it recorded, so many bugs raise no error: the loss falls and the weights are
wrong. Each of these was planted and caught:

| mistake | what goes wrong | planted as |
| --- | --- | --- |
| Binding a new batch to a new tensor | the graph keeps reading the old one | <img src="assets/chips/stale_input_pointer.svg" alt="stale_input_pointer" height="24"> |
| Learning rate fixed at capture | the schedule never reaches the graph | <img src="assets/chips/capture_time_constant_lr.svg" alt="capture_time_constant_lr" height="24"> <img src="assets/chips/vec_frozen_lr.svg" alt="vec_frozen_lr" height="24"> |
| Random numbers baked into the graph | every replay reuses one draw | <img src="assets/chips/vec_rng_baked.svg" alt="vec_rng_baked" height="24"> |
| `.item()` in the replay loop | the CPU stalls on every step | <img src="assets/chips/item_in_window.svg" alt="item_in_window" height="24"> <img src="assets/chips/vec_host_sync_in_window.svg" alt="vec_host_sync_in_window" height="24"> |
| Reusing a host buffer for async copies | a later window overwrites an earlier one | <img src="assets/chips/single_async_buffer.svg" alt="single_async_buffer" height="24"> |
| Gradients not reset between replays | they pile up step after step | <img src="assets/chips/vec_grads_not_reset.svg" alt="vec_grads_not_reset" height="24"> |
| Models in one graph sharing gradients | one model's training depends on the others | <img src="assets/chips/vec_cross_seed_leak.svg" alt="vec_cross_seed_leak" height="24"> |
| Lower precision switched on | results drift from the reference | <img src="assets/chips/vec_tf32_on.svg" alt="vec_tf32_on" height="24"> <img src="assets/chips/vec_bf16_autocast.svg" alt="vec_bf16_autocast" height="24"> <img src="assets/chips/vec_fp16_autocast.svg" alt="vec_fp16_autocast" height="24"> |

[All 31](#results-rtx-4090-modular-addition-p113) also cover optimizer and model mistakes. Shape
changes and data-dependent `if`s are not covered.

<!-- source: results/kill_matrix.json (all rows above killed); app/gpu_canary.py, app/vec_canary_faults.py -->

## Requirements

- Python 3.12 and `uv`. CPU checks run anywhere.
- GPU checks: one RTX 4090, PyTorch 2.15.0+cu132, NVIDIA driver 570+ (tested on 595), Ubuntu 22.04.

## Limitations

- **A repeatable fault in your own trainer can pass** the bit-identical check (frozen learning rate,
  stale pointer, TF32). Compare with a known-good copy ([checking parity](docs/extending.md#checking-parity)).
- **Only one step is checked exactly.** Full runs drift from rounding, so [a person reads
  them](docs/method/judging_full_runs.md).
- **One model, one task:** the Nanda et al. grokking transformer ([config](configs/nanda-113.toml)).

[The other limitations](docs/limitations.md): canaries, async copies, tolerances and speed numbers.

## What this demonstrates

- **Enforced layering:** import-linter contracts (`[tool.importlinter]` in `pyproject.toml`) keep I/O
  and the GPU driver out of the core and the broken trainers away from the real ones.
- **Tested checks:** Hypothesis property tests in `tests/property/`; `tests/unit/test_kill_matrix.py`
  fails when a planted bug goes uncaught.
- **Fixed results schema:** `schemas/results.v2.json`, enforced by `tests/unit/test_results_schema.py`.

## Development

`make check` (the same as `./check.sh`) runs the gate: ruff, basedpyright, the layer contracts and
the CPU tests. `make test` runs only the CPU tests (`uv run pytest -q -m "not gpu"`). GPU tests:
`uv run pytest -m gpu` (needs a CUDA GPU; run by hand on the RTX 4090, never in CI).

## Design

<details>
<summary>What the repo set out to do and why: requirements, decisions, method notes</summary>

- Requirements: [certify a CUDA-graph trainer before any speedup is quoted](docs/prd/PRD-001-north-star.md)
- Decisions, in [docs/decisions/](docs/decisions/):
  - [The reference is an eager oracle independent of the fast arithmetic](docs/decisions/ADR-0001-independent-eager-oracle.md)
  - [Floating-point margins derived from the operation, graded per element by an fp64 arbiter](docs/decisions/ADR-0002-derived-floating-point-margins.md)
  - [Full-run drift graded as equivalence to an A/A control](docs/decisions/ADR-0003-drift-as-equivalence-to-the-aa-control.md) (superseded by the decision that full runs are guidance only)
  - [One backend port with a single composition root](docs/decisions/ADR-0005-one-backend-port-one-composition-root.md)
  - [A speedup number cannot exist next to a red stage](docs/decisions/ADR-0007-no-speedup-number-next-to-a-red-stage.md)
  - [A locked SM clock and an exclusive GPU as preconditions for timing](docs/decisions/ADR-0009-locked-sm-clock-and-exclusive-gpu.md)
  - [Trainers broken on purpose prove that the checks bite](docs/decisions/ADR-0012-planted-bug-canaries-prove-the-checks-bite.md)
  - [Parity means bit-identical; a check within a tolerance is a similarity check](docs/decisions/ADR-0015-parity-means-bit-identical.md)
  - [Full training runs are guidance for the reader, not validation](docs/decisions/ADR-0021-full-runs-are-guidance-not-validation.md)
- Method notes:
  - [How parity and similarity runs are made and what they prove](docs/method/parity_and_similarity_runs.md)
  - [Pinned source excerpts](docs/method/pinned_source_excerpts.md)
  - [Step speed from the logged runs](docs/method/step_speed_from_logs.md)
  - [How to judge a full run](docs/method/judging_full_runs.md)
  - [Error limits: definitions and worked values](docs/theory/margins.md)
  - [exp and log error: the measurements behind the limits](docs/theory/exp_log_ulp.md)
- [Licences of models, corpora and dependencies](docs/licences.md)

</details>

## Citation

See [CITATION.cff](CITATION.cff).

## Licence

MIT, see `LICENSE`. Models, corpora and dependencies: [docs/licences.md](docs/licences.md).
