# Limitations

The three main limitations are on the [front page](../README.md#limitations). These are the rest.

- **Three canaries are really one.** `vec_tf32_on`, `vec_tf32_matmul_and_cudnn` and
  `vec_fastmath_matmul` give bit-identical output on this model. It has no convolutions, and the
  medium matmul mode lands on the same TF32 kernels. Three settings to catch, one effect.
- **The async lane's host side isn't stressed.** We check its numbers bit for bit against the
  synchronous twin. But the metrics are only read after a synchronize and close, and the one async
  canary overwrites a buffer on purpose instead of racing a device-to-host copy.
- **The host-sync guard only wraps the canaries,** not the shipped replay loops.
- **The one-step tolerances rest on few seeds.** They were set on 8 probe seeds at steps 1, 2, 10
  and 100, and by step 1000 the ratio is already 0.84. We re-measured the loss and logits floors on
  32 probe seeds (`utils/measure_s4_floors.py --seeds 32`, 4090): worst case 1.33 and 10.66 ulps
  against constants of 2 and 16, so 1.5x headroom each. The gradient and parameter floors weren't
  re-measured.
- **An unexplained 100-step gap.** In the 100-seed runs the CUDA-graph and many-model lanes memorize
  at step 700 and 800. Metrics are logged every 100 steps, so every seed lands in one
  window, and we can't tell if the gap is real or a boundary effect. We haven't looked into it.
- **The speed numbers are a guide.** The 32-model figure is one timed run, never certified, and
  is compared with an eager rate from a separate 2,000-step bench.
