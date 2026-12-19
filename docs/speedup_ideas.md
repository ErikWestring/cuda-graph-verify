# Speed-up ideas worth a look

A CUDA graph records one training step and replays it with a single call. It pays off when the CPU
stays out of the way between replays, so most of the work is removing the places where Python stops
to wait for the GPU.

```python
# before: each .item() stops the CPU until the GPU catches up
loss_log.append(loss.item())

# after: the graph leaves its metrics on the GPU, and the loop only queues a copy
g_full.replay()
metrics_on_gpu[step].copy_(step_metrics)
```

- **Log on the GPU.** Write each step's metrics into a preallocated GPU buffer.
- **Copy out in bulk, without waiting.** Copy a window of rows into pinned host memory with
  `non_blocking=True` and record a CUDA event. A writer thread waits on the event while training
  continues ([`async_io.py`](../src/cgeval/adapters/async_io.py)).
- **Synchronize only when you must.** The trainer computes and keeps its metrics on the GPU, so its loop
  waits for the GPU only at checkpoints
  ([`_src_trainer.py`](../src/cgeval/adapters/_src_trainer.py)).
- **Record two graphs.** One computes the metrics and one skips them, for the steps you don't log.
- **Put several small models in one graph.** This is where the [7.4x speedup](../README.md) comes from.

In eager mode the CPU launches about 190 GPU kernels and waits on the GPU about 19 times per step.
With a CUDA graph the loop makes one launch per step and does not wait. Then check that the faster
trainer still computes the same thing, which is what [this repo](../README.md) does.

<!-- source: results/profile/eager_gpu/summary.json: kernel_launches_per_seed_step 189.51, host_syncs_per_seed_step 19.49; results/profile/cudagraph/summary.json: graph_launches_per_seed_step 1.0 -->
