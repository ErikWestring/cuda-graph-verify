# exp and log error: measurements behind ADR-0002

`utils/measure_exp_log_ulp.py` compares fp32 results with a fp64 result rounded to float32 (seed 0): exp on 4,000,000 points in [-30, 0], log on 4,000,000 points in [1, 512], softmax and log_softmax on a 1024 x 512 standard-normal matrix.

| Operation | CPU max ULP | RTX 4090 max ULP |
|---|---|---|
| exp | 1 | 2 |
| log | 1 | 1 |
| softmax (all probabilities) | 8 | 7 |
| log_softmax | 2 | 1 |

The assumed `exp_log_ulp = 2.0` equals the measured exp maximum on the 4090 and bounds the others for exp and log. The whole-softmax error (8 ULP at most) is far below the margin's c_f of 518 ULPs at n = 512. The sample is random, not exhaustive. So 2.0 is a bound we observed, not one we proved.

## Arbiter floor

Worst cases on correct code, in ulps of the scale, against the policy's k. These are eager GPU against CPU over 8 seeds at steps 1, 2, 10 and 100. Measured against the fp64 step instead, loss and logits read 1.28 and 9.64 on 8 seeds and 1.33 and 10.66 on 32 ([margins](margins.md), [limitations](../limitations.md)).

| Tensor group | Worst case | k |
|---|---|---|
| loss | 0.42 | 2 |
| logits | 5.9 | 16 |
| gradients | 19 | 64 |
| parameters | 66 | 256 |

- A floor sized to each element's own ulp failed correct GPU code by 1e9.
- Eager GPU at step 1000: largest error 4.0e-9 against the CPU's 3.1e-9, and a per-element comparison rejects 15 tensors.
- ReLU gate flip, seed 106, step 2: one pre-activation at 2.06e-8, `mlp.b_in` off by 2.3e-5. `arbiter_kink_ulps = 64` is chosen, not measured.
- Planted softmax scaling by one part in 1/eps on the eager step: eps 3e-6 passes unseen, eps 1e-5 (about 170 fp32 ulps) fails, against a clean worst case of 0.84 of the bound. No script reproduces this one, so its exact fault isn't recorded. The scripted run in [parity and similarity runs](../method/parity_and_similarity_runs.md#what-the-s4-limit-catches) scales only the first layer's attention pattern and reads different figures (10.3 at 1e-5, 0.99 at 1e-6).
