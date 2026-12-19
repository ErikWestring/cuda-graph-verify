# Vectorized CUDA graph, FP32, 32 seeds in one batch, 10,000 steps, one RTX 4090

Measured with the source trainer (`vectorized_async_v2`), not with
`cgeval bench`. The run script isn't in this repo, so these figures can't be reproduced from it.

- FP32 (`matmul_precision: highest`), logging every 100 steps and weight decay x7 while grokking.
- The whole step is compiled and captured once (31.3 s), then all 32 seeds train together.
- One timed run.

| seeds | train s | steps/s | seed-steps/s | against eager GPU (252) |
|---|---|---|---|---|
| 32 | 170.92 | 59 | 1872 | 7.4x |

This run's rate leaves out the build. The eager figure is the stepping-only rate from the
[paired bench](paired_bench_2000_steps.md): FP32, a separate 2,000-step run.

All 32 seeds reached 95% test accuracy, between logged steps 1101 and 3201, and finished at 0.999
or better.
