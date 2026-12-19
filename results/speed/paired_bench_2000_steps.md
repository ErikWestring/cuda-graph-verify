# One model per graph against eager GPU, paired, on a quiet RTX 4090

Command: `cgeval bench cudagraph --baseline eager_gpu --seeds 2 --rounds 3 --steps 2000`, Nanda
spec (p=113, d_model 128, d_mlp 512). The run started after the 4090 had read at most 2%
utilization for 60 seconds in a row. `nvidia-smi pmon` sampled every second during the run: the
bench was the only process using the GPU's SMs, apart from two one-second samples of the desktop
shell at 8%. Another process held 1792 MiB of memory and did no compute. The CPU was not idle
(load average about 11 on 28 cores).

```text
cudagraph: 1.20x eager_gpu end to end, 1.21x stepping only, noise 1.15 (OK)

trainer                end to end  stepping only  (seed-steps/s)   step time
cudagraph                     301            304                     6.579 ms
eager_gpu                     252            252                     7.948 ms

capture and setup are repaid after 180 seed-steps
```

Each trainer ran 3 timed rounds and the table compares the medians. "noise" is the slowest round
over the fastest of an A/A arm, the eager baseline timed twice: 1.20x sits just above it. One model
per graph is a little faster than eager at this size. Most of a step is GPU
compute (about 3.4 ms of kernels per replay), so the graph can only save the launch and sync time
around it.
