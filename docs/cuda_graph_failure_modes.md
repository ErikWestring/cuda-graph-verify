# CUDA graph training: common failure modes and how to fix them

A CUDA graph records one training step and replays it. Anything the step did on the CPU is recorded
once and not redone. That is where the speed comes from, and also where the silent bugs come from:
the loss still goes down, but the numbers are wrong. For each failure mode this page shows how it
looks, why a loss curve hides it, how this eval catches it and how to fix it.

Each mode says whether the eval has a canary for it (a bug broken on purpose, see the
[kill matrix](../README.md)) or only names it as a known gap. The fixes follow NVIDIA's
[CUDA Graph Best Practice for PyTorch](https://docs.nvidia.com/dl-cuda-graph/latest/torch-cuda-graph/quick-checklist.html).

## 1. Stale input pointer

- **What happens:** the graph records the memory address of its input tensors. A new batch assigned
  to a new tensor is never read; every replay trains on the capture-time batch.
- **Why it hides:** the loss falls, because model fits the one batch it keeps seeing.
- **Caught by:** `stale_input_pointer` (bitwise comparison with a correct trainer).
- **Fix:** allocate static input tensors before capture and fill them with `.copy_()` each step.

## 2. Async copy buffer reused too early

- **What happens:** a host-to-device copy overlaps the replay and overwrites the buffer before the
  graph has read it.
- **Why it hides:** the data is valid but a step late or half-written, which a loss curve absorbs.
- **Caught by:** `single_async_buffer` (bitwise comparison with the synchronous trainer).
- **Fix:** double-buffer the input and order the copy and the replay with stream events.

## 3. Host value frozen at capture

- **What happens:** a Python number used while capturing (learning rate, step counter, scale) is
  baked into the graph. The host updates it later, and the graph keeps the old value.
- **Why it hides:** training still converges, just on the wrong schedule.
- **Caught by:** `capture_time_constant_lr` (a decaying learning rate; the frozen run drifts by
  millions of ULPs).
- **Fix:** keep every changing value in a GPU tensor that the graph reads, and update that tensor
  between replays.

## 4. Host sync inside the captured window

- **What happens:** `.item()`, `.cpu()`, `torch.cuda.synchronize()` or a Python branch on a tensor
  value forces the GPU to wait for the CPU. During capture it fails; in a replay window it silently
  removes the speedup.
- **Why it hides:** the numbers are right; only the time is wrong.
- **Caught by:** `item_in_window` (raises on any host sync in the metric window). This one is
  caught by an exception, not by a graded numerical check.
- **Fix:** use `torch.where` instead of branching on a value, and read metrics after the replay.

## 5. Random state baked at capture

- **What happens:** the random seed and offset are recorded, so dropout or noise draws the same
  values on every replay.
- **Why it hides:** the loss looks normal; the regularization quietly stops regularizing.
- **Caught by:** `vec_rng_baked` (bitwise comparison with a correct many-model trainer).
- **Fix:** use PyTorch's graph-safe generator state, and register any custom `torch.Generator` with
  `CUDAGraph.register_generator_state()` before capture.

## 6. Gradients not reset

- **What happens:** gradients accumulate across replays instead of being rewritten.
- **Why it hides:** the update is a few times too large; a loss curve shows instability at most.
- **Caught by:** `vec_grads_not_reset` (bitwise comparison with a correct many-model trainer).
- **Fix:** call `zero_grad(set_to_none=True)` before capture, so the backward pass inside the graph
  writes fresh static gradient tensors on every replay. The trainers here do this before capture
  (`src/cgeval/adapters/_src_capture.py`, in `warmup_and_restore`).

## 7. Memory pool aliasing

- **What happens:** graphs that share a memory pool reuse each other's buffers. Replaying them in the
  wrong order, or in parallel, corrupts the data (see NVIDIA's memory-issues page).
- **Why it hides:** the corruption depends on timing, so a single test run can pass.
- **Caught by:** no canary. A canary that reads a gradient after another graph replays in the shared pool cannot be told apart from reading a stale buffer.
- **Fix:** replay graphs that share a pool in the order they were captured, never in parallel, and
  give each graph its own pool when the order cannot be guaranteed.

## 8. Seeds that influence each other in a batched graph

- **What happens:** several seeds train in one graph, and a shared reduction or buffer lets one seed
  change another's result.
- **Why it hides:** every seed still trains; each one is slightly off.
- **Caught by:** the lane-coupling check (change one seed, the others must stay bit-identical)
  and `one_seed_wd_multiplier`. The vec_cross_seed_leak canary plants a shared buffer.
- **Fix:** keep every reduction per seed, and compare each seed against a one-seed run.

## 9. Fast-math arithmetic

- **What happens:** fused kernels and reduced precision round differently from eager PyTorch, so the
  results differ by more than a rerun would.
- **Why it hides:** the difference is small and looks like noise.
- **Caught by:** the derived error margins (per operation, then per training step). Canaries
  for reduced precision turned on silently (`vec_tf32_on`, `vec_bf16_autocast`, `vec_fp16_autocast`,
  `vec_fastmath_matmul`) are killed by the bitwise comparison. So is `vec_near_threshold_math`, an
  error planted at 5 times the AdamW margin: outside the margin, but below the 10x ratio at which
  the per-operation stage counts a kill.
- **Fix:** do not guess a tolerance. Derive it from the arithmetic, and test against an fp64 reference.

## Every canary and the mode it stands for

Eight of the nine modes above have a canary; mode 7 has none. Results are in
[`results/kill_matrix.json`](../results/kill_matrix.json). Names starting with `vec_` are planted in
the canary copy of the vectorized (many-seed) trainer.

| Mode | Canaries |
|---|---|
| 1. Stale input pointer | `stale_input_pointer`, `vec_stale_input_pointer` |
| 2. Async buffer reused too early | `single_async_buffer` |
| 3. Host value frozen at capture | `capture_time_constant_lr`, `vec_frozen_lr` |
| 4. Host sync in the window | `item_in_window`, `vec_host_sync_in_window` |
| 5. Random state baked at capture | `vec_rng_baked` |
| 6. Gradients not reset | `vec_grads_not_reset` |
| 7. Memory pool aliasing | none (see mode 7) |
| 8. Seeds influencing each other | `vec_cross_seed_leak`, `one_seed_wd_multiplier` |
| 9. Fast-math arithmetic | `vec_tf32_on`, `vec_tf32_matmul_and_cudnn`, `vec_bf16_autocast`, `vec_fp16_autocast`, `vec_fastmath_matmul`, `vec_near_threshold_math` |

The other canaries are not specific to CUDA graphs:

- **Wrong maths in the step**, caught by the per-operation margins in any trainer:
  `no_weight_decay`, `wrong_beta2`, `bias_correction_off_by_one`, `adamw_eps_1e7`,
  `wd_off_after_5k`, `missing_inv_sqrt_d_head`, `attn_scale_uses_d_model`, `mask_off_by_one`,
  `head_transposed_w_o`, and `stale_step_counter` (in a graph, a frozen step counter is one way to
  get mode 3).
- **Wrong learning rate:** `lr_off_by_10pct`, caught by the one-step check against fp64.
- **Corrupted data in the trainer:** `vec_bit_flip` (one weight bit flipped after capture) and
  `vec_label_misaligned` (labels shifted by one row after capture).
- **Check of the calibration itself:** `noise_on_cpu_rerun`.

## Canaries by real-fault category

The categories are the five top-level ones of the [taxonomy of real faults in deep learning
systems](https://arxiv.org/abs/1910.11015) (Humbatova et al., ICSE 2020), with the Training
subcategories shown. Each canary is placed in its nearest category; the placement is a judgment, not
a result of the taxonomy. The taxonomy has no category for a faulty check, so `noise_on_cpu_rerun`
sits apart. Counts are from `results/kill_matrix.json`.

| Category | Canaries | Killed |
|---|---|---|
| Training: optimiser | `no_weight_decay`, `wrong_beta2`, `stale_step_counter`, `bias_correction_off_by_one`, `adamw_eps_1e7`, `wd_off_after_5k`, `one_seed_wd_multiplier` | 7 of 7 |
| Training: hyperparameters | `capture_time_constant_lr`, `vec_frozen_lr`, `lr_off_by_10pct` | 3 of 3 |
| Training: preprocessing of training data | `vec_label_misaligned` | 1 of 1 |
| Training: training process | `vec_grads_not_reset`, `vec_rng_baked` | 2 of 2 |
| Model: layers | `missing_inv_sqrt_d_head`, `mask_off_by_one`, `head_transposed_w_o`, `attn_scale_uses_d_model` | 4 of 4 |
| Tensors and inputs | `stale_input_pointer`, `vec_stale_input_pointer`, `vec_cross_seed_leak`, `vec_bit_flip` | 4 of 4 |
| GPU usage | `single_async_buffer`, `item_in_window`, `vec_host_sync_in_window`, `vec_tf32_on`, `vec_tf32_matmul_and_cudnn`, `vec_bf16_autocast`, `vec_fp16_autocast`, `vec_fastmath_matmul`, `vec_near_threshold_math` | 9 of 9 |
| API | none | 0 of 0 |
| Outside the taxonomy | `noise_on_cpu_rerun` | 1 of 1 |
