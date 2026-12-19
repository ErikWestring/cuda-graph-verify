# Step speed from the logged runs

Source: the logged results of the upstream repo, `benchmark/perf/compile_e2e_4090_*` (RTX 4090 only). Every number in the log tables is read from a committed `results.json` and its
`manifest.json`; the paired `cgeval bench` rows were measured here. Read it as a guide, not a gate.

## What the logs measure

The `graph` variant is the source's vectorized CUDA-graph trainer, which trains N seeds in one
graph: the cgvec trainer. `steps/s` is graph steps per second, `seed-steps/s` is `steps/s` times the
seed count. The `compile_*` and `reduce_overhead` variants are torch.compile rows; every one of them
failed its parity gate (`parity` False), so they are listed but are not comparable trainers.

## Table

| commit | tree | seeds | steps | variant | matmul | steps/s | seed-steps/s | x vs graph | parity |
|---|---|---|---|---|---|---|---|---|---|
| 0a88202 | dirty | 8 | 50 | graph | - | 79 | 634 | 1.00 | True |
| 0a88202 | dirty | 8 | 50 | compile_graph | - | 103 | 823 | 1.30 | False |
| 0a88202 | dirty | 8 | 50 | autotune_graph | - | 217 | 1732 | 2.73 | False |
| 0a88202 | dirty | 8 | 50 | reduce_overhead | - | 208 | 1668 | 2.63 | False |
| 0a88202 | dirty | 8 | 50 | graph | - | 180 | 1437 | 1.00 | True |
| 0a88202 | dirty | 8 | 50 | compile_graph | - | 226 | 1805 | 1.26 | False |
| 0a88202 | dirty | 8 | 50 | autotune_graph | - | 211 | 1688 | 1.17 | False |
| 0a88202 | dirty | 8 | 50 | reduce_overhead | - | 207 | 1660 | 1.15 | False |
| 0a88202 | dirty | 8 | 20 | graph | - | 80 | 637 | 1.00 | True |
| 0a88202 | dirty | 8 | 20 | compile_graph | - | 104 | 831 | 1.30 | False |
| 0a88202 | dirty | 8 | 20 | graph | - | 78 | 627 | 1.00 | True |
| 0a88202 | dirty | 8 | 20 | compile_graph | - | 100 | 802 | 1.28 | False |
| 0a88202 | dirty | 8 | 50 | graph | - | 78 | 622 | 1.00 | True |
| 0a88202 | dirty | 8 | 50 | compile_graph | - | 103 | 821 | 1.32 | False |
| 0a88202 | dirty | 8 | 50 | autotune_graph | - | 101 | 806 | 1.30 | False |
| 0a88202 | dirty | 8 | 50 | reduce_overhead | - | 101 | 805 | 1.29 | False |
| 0a88202 | dirty | 8 | 50 | graph | - | 83 | 661 | 1.00 | True |
| 0a88202 | dirty | 8 | 50 | compile_graph | - | 102 | 819 | 1.24 | False |
| 0a88202 | dirty | 8 | 50 | autotune_graph | - | 101 | 805 | 1.22 | False |
| 0a88202 | dirty | 8 | 50 | reduce_overhead | - | 101 | 811 | 1.23 | False |
| b61a8cb | dirty | 8 | 3000 | graph | - | 227 | 1816 | 1.00 | True |
| b61a8cb | dirty | 8 | 3000 | compile_graph | - | 328 | 2627 | 1.45 | False |
| b61a8cb | dirty | 8 | 3000 | autotune_graph | - | 317 | 2536 | 1.40 | False |
| b61a8cb | dirty | 8 | 3000 | reduce_overhead | - | 323 | 2580 | 1.42 | False |
| b61a8cb | dirty | 8 | 3000 | graph | - | 225 | 1799 | 1.00 | True |
| b61a8cb | dirty | 8 | 3000 | compile_graph | - | 324 | 2595 | 1.44 | False |
| b61a8cb | dirty | 8 | 3000 | autotune_graph | - | 312 | 2500 | 1.39 | False |
| b61a8cb | dirty | 8 | 3000 | reduce_overhead | - | 318 | 2544 | 1.41 | False |

## Reading

- The compile variants show 1.15 to 1.45 times over `graph` in the earlier runs (8 seeds,
 20 to 3000 steps), except one 50-step run where two of them read 2.6 to 2.7 times. None of them
 passes parity, so they do not count as a speedup.
- Fresh runs on the 4090 (`cgeval bench`), timed
  end to end with graph capture and all other overhead counted, rate = seeds x steps / wall seconds.
  Model: the Nanda spec (p=113, d_model 128, d_mlp 512), the same as the logs above.

  | trainer | seeds x steps | seed-steps/s |
  |---|---|---|
  | cudagraph, seeds in turn | 4 x 1000 | 276 |
  | cudagraph, seeds in turn | 2 x 10 000, median of 3 rounds | 292 |
  | eager GPU | 2 x 10 000, median of 3 rounds | 272 |

  The two 2 x 10 000 rows are paired `cgeval bench` rounds with an A/A arm: cudagraph is 1.07 times
  eager GPU (A/A spread 1.09). The GPU was shared with another job (`ALLOW_BUSY_GPU=1`), so read
  them as a guide.

## Caveats

- Every manifest has `git_dirty: true`, including the 1db9f07 runs, so none of these is a clean
 checkout. A clean rerun is still to be done, and this table doesn't replace it.
- The earlier rows with 20 and 50 steps are dominated by capture and compile time; read the
 3000 and 10 000 step rows only.
- Several rows are repeats of the same configuration with different values (for example the 8-seed,
 50-step rows from the earlier run): you can see the run-to-run spread, but we don't summarise it here.

## Missing trainer pairs

These logs hold no CPU eager, no GPU eager and no single-seed (non-vectorized) cudagraph row on the
4090, so the four-way comparison CPU, GPU eager, cudagraph and cgvec cannot be filled from old logs.
The only eager baseline in the source logs is measured on a different GPU, which is out of scope. Those three
trainers will need measuring if someone asks for it.

## Other GPUs in the source logs

The source repo has no committed seed-steps/s result for the RTX 3060 or for any older workstation.
Its 3060 smoke runs are correctness smokes (one seed, 2000 steps) with no recorded rate. The one
3060 number is a prose note in the session log: a 16-seed full graph step took 59 ms, about 17
steps/s or about 270 seed-steps/s. It names no commit, matmul mode or parity result, so it is not
in the table. The `eval_perf_vectorized_*` runs on the 4090 time the forward, gradient and eval
kernels in isolation, not whole training steps, so they are not seed-steps/s either.
