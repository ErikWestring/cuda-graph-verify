# What is checked

Green is a pass, red a fail, grey is skipped or not run. The stage figures come from
[`results/nanda-113`](../../results/nanda-113/report.md); redraw them with
`uv run python scripts/render_validation.py`.

## S0 preflight

The environment must match the pin. The shipped run waived two checks: locked clocks and
exclusive use of the GPU.

![S0 preflight](img/s0_preflight.svg)

## S1 CPU rerun

Two CPU runs of the same seeds must agree bit for bit.

![S1 CPU rerun](img/s1_cpu_rerun.svg)

## S2 per operation

Each device operation must stay within its [derived margin](../theory/margins.md).

![S2 per operation](img/s2_per_op.svg)

## S3 bit exact

A lane must reproduce its reference with 0 ULP difference, with no coupling between seeds.

![S3 bit exact](img/s3_bit_exact.svg)

## S4 one step against fp64

Tensors at steps 1, 2, 10, 100 and 1000 must stay within the error bound of an fp64 arbiter.

![S4 one step](img/s4_one_step.svg)

## Pair check

Every lane against every other, as error over bound. This is a 10-step run, stored in the
[pair matrix report](../../results/s4_pair_matrix/report.md).

![S4 pairs](img/s4_pairs.svg)

## Canaries and kill matrix

We plant known bugs to show that a check catches them. All of them were run and killed in the
stored [kill matrix](../../results/kill_matrix.json).

![Kill matrix](../../assets/kill_matrix.svg)

## Run details and caveats

The README's results, with what they cover and what they don't.

**The run.** 1000 steps and 8 probe seeds (`configs/nanda-113.toml`), on a shared GPU with
`gpu_exclusive` and `clocks_locked` waived, from a working tree with uncommitted changes (see
`results/nanda-113/env.json`). 1000 steps end before the grokking transition (about step 2500), so
bit-exact reruns and the one-step checks cover only the memorization phase, not grokking or
weight-decay cleanup. No probe seed grokked, so the first stage has no onset limit and onset
agreement between trainers is not graded.

**Bit-identical reruns.** "Bit-identical" means every weight has exactly the same value, not just a
close one. A GPU can change a result through the order of additions, a stale buffer or a leak
between models, and any of those flips a bit. This is measured, not guaranteed: it holds for this
machine, these seeds and 1000 steps. Different trainers (CPU against GPU, say) are never
bit-identical; the one-step check grades them against an error bound.

- The two CUDA-graph versions do the same arithmetic, so each is checked against the other instead
  of against a second run of itself. The async check compares numbers only; it does not stress the
  host-side copy race.
- For the many-model trainer the seed-change test passes with one warning: after 1000 steps the total
  parameter norm of a seed trained in a batch differs by 0.15 from the same seed trained alone,
  which the check reads as batched-versus-single numeric noise
  ([verdicts](../../results/nanda-113/verdicts.json)). Over the unit test's 10 steps the same
  comparison differs by at most 1.9e-6.

**One step.** The loosest pairs are the GPU lanes against the CPU (about 0.29 of the derived bound):
GPU kernels round differently from the CPU, and the limit is set to allow for that. For the
graph trainers the one-step check runs eagerly or on a fresh one-step graph; it does not replay a
long-running graph, so capture and replay faults are found by the bitwise comparison only.

**Planted bugs.** The 18 CUDA-graph bugs (the `vec_*` rows and four graph rows) are run by hand on
an RTX 4090 (`uv run cgeval demo-canary --gpu`); CI has no GPU, so it runs the other 13 rows and
checks the shipped table.

**Speed.** 32 models in one graph in FP32 run 7.4x eager GPU: one timed run
([run](../../results/speed/vectorized_fp32_32_seeds_10000_steps.md)) against the eager rate of a
separate [paired bench](../../results/speed/paired_bench_2000_steps.md). The launch and sync columns come from a separate nsys
profile of 2 seeds for 200 steps (the many-model trainer ran 2 models), which includes graph
capture and its synchronizations. Kernels inside a replayed graph are not counted as launches, only
the graph launch is.
