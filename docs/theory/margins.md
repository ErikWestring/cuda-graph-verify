# Validation margins: definitions and worked values

cgeval runs one training recipe in several *trainers* (`cpu`, `eager_gpu`, `cudagraph`, `cgvec`) and
must decide whether two trainers computed the same thing. In fp32 they can't agree bit for bit. So
each check uses a *margin*: the largest difference that rounding alone can explain. This note
defines every margin, works one example of each for the nanda-113 config, and says where each
number comes from. The decision behind it is ADR-0002
(`docs/decisions/ADR-0002-derived-floating-point-margins.md`).

Every number below is printed by `utils/margins_numbers.py` ([Reproduce](#reproduce)), which
calls the real code. Each number carries one label:

- **[exact]**: follows from the config and the formulas; every machine gets the same value.
- **[measured]**: comes from running the code; another machine, seed or step gives other values.
- **[choice]**: a constant someone picked; you can argue for it, but not derive it.

## 1. Setting and notation

nanda-113 (`configs/nanda-113.toml`) [exact]: modulus p = 113, d_model = 128, n_heads = 4,
d_mlp = 512, one layer, so d_head = d_model / n_heads = 32; n_ctx = 3 input tokens (a, b, =; the
`ModelSpec` default). AdamW: lr = 1e-3, beta1 = 0.9, beta2 = 0.98, eps = 1e-8, weight_decay = 1.0.
Train set: n_train = floor(0.3 * 113^2) = floor(3830.7) = 3830 samples, trained as one full batch.
n_steps = 1000, n_seeds = 8.

Symbols:

- **u**, the unit roundoff of fp32: u = 2^-24 = 5.960e-8. Rounding a real number to fp32 changes
  it by a relative amount of at most u (`MarginPolicy.unit_roundoff`).
- **ulp(x)**, the unit in the last place: the gap from |x| to the next larger fp32 number,
  `np.spacing(np.float32(|x|))`. For |x| in [2^e, 2^(e+1)) it is 2^(e-23), so
  u|x| < ulp(x) <= 2u|x|. Example: ulp(1.0) = 2^-23 = 2u = 1.192e-7.
- **ULP distance**: how many fp32 numbers lies between two fp32 values (`core/numerics/ulp.py`).
- **eager trainer**: the plain PyTorch trainer the others are measured against (`Role.REFERENCE`);
  **fp64 reference**: the same step in float64 on the CPU, taken as the exact answer.

**S2** checks single operations on synthetic inputs against a margin from a published rounding
bound (section 2). **S3** requires bit-identical runs (ULP distance 0) and uses no margin. **S4**
checks one real training step per tensor against fp64, then trainers pairwise (sections 3 and 4).

## 2. S2: per-operation margins (`core/numerics/margins.py`, `op_harness.py`)

S2 builds six cases (`op_harness.build_op_cases`). Each runs one op twice on the same random
inputs (fixed seeds): once in fp32 on the CPU (the *oracle*) and once in fp32 on the trainer's device
(the *fast* side). Both sides round, so a margin must cover two fp32 errors; that is the factor 2
in 2.1 and 2.3. The sizes are [exact]: batch 64 (`_BATCH`) and, for the softmax, 4 heads
(`_SOFTMAX_HEADS`, fixed whatever n_heads is).

| case | op kind | n, reduction length | M, output elements |
|---|---|---|---|
| attn_scores | inner product | d_head + 2 = 34 | 64 x 3 x 4 = 768 (batch, key positions, heads) |
| attn_out_proj | inner product | n_heads x d_head = 128 | 64 x 128 = 8192 (batch, d_model) |
| attn_softmax | softmax | n_ctx = 3 | 64 x 3 x 4 = 768 |
| adamw_update | AdamW | 1 (not used) | 128 x 512 = 65536 (one d_model x d_mlp weight) |
| adamw_update_tiny_v | AdamW, moments near 1e-9 | 1 (not used) | 65536 |
| adamw_update_step_5k | AdamW at step 5000 | 1 (not used) | 65536 |

### 2.1 Inner product

For one output x . y = sum_k x_k y_k of length n, let s = sum_k |x_k| |y_k|, the size of the
operands. Higham and Mary (2019, Thm 3.1) show that the fp32 error is at most about
lam sqrt(n) u s, except with a small probability, where lam sets the confidence:

    lam = sqrt(2 ln(4 n M / alpha)),    alpha = 0.01 [choice]

The theorem fails for one inner product with probability at most 2n exp(-lam^2 / 2); over M
outputs and 2 sides that is 4 n M exp(-lam^2 / 2) = alpha. The theorem assumes the rounding errors are
independent random variables of mean zero; for BLAS kernels that is an assumption, not proven. The always-true bound is gamma_n s,
gamma_n = n u / (1 - n u). For the difference of the two sides (`MarginPolicy.margin`):

    probabilistic:  min(2 lam sqrt(n) u, 2 gamma_n) * s
    deterministic:  2 gamma_n * s

The code uses the first-order term lam sqrt(n) u where the theorem has exp(lam sqrt(n) u + ...) - 1;
here they differ by a relative 1e-5 or less. Values [exact]:

| case | n | M | lam | 2 lam sqrt(n) | 2 gamma_n | probabilistic / s | deterministic / s |
|---|---|---|---|---|---|---|---|
| attn_scores | 34 | 768 | 5.685 | 66.30 u | 68.00 u | 3.952e-6 | 4.053e-6 |
| attn_out_proj | 128 | 8192 | 6.302 | 142.6 u | 256.0 u | 8.499e-6 | 1.526e-5 |

At n = 34 the terms are close; at both lengths the min takes the sqrt(n) term. M
enters only through a logarithm: M = 1e6 instead of 8192 raises lam from 6.302 to 7.023. For
attn_scores, s is divided by sqrt(d_head) because the scores are, and n counts the dot product's
d_head = 32 plus two roundings: sqrt(d_head) to fp32 and the division (`_ATTN_SCALE_ROUNDINGS`).

Worked example [exact]: in attn_out_proj (z ~ N(0, 1), W_O ~ N(0, 1/d_model)) the output with the
largest operands has s = 10.23, so its margin is 8.499e-6 x 10.23 = 8.69e-5.

### 2.2 Softmax and log-softmax

For a softmax over n scores z, p_i = exp(z_i) / sum_j exp(z_j), the margin is
(`MarginPolicy.softmax_margin`, ADR-0002 point 3)

    softmax:      propagated_i + 2 (c_f + h_i) u p_i                              relative to p_i
    log-softmax:  propagated_i + 2 (c_f + h_i + |z_i| + |logsumexp z|) u          absolute
    c_f = 2 exp_log_ulp + n + 2
    h_i = |d_i| + sum_j p_j |d_j|,    d = z - max z

The margin bounds the difference between two fp32 results, and each may be off from the exact value
by one rounding term, so the term counts twice (triangle inequality), as in the inner product and
AdamW margins.

c_f counts rounding steps: roughly n for the sum of n exponentials, 2 exp_log_ulp for exp (one ulp is up to 2u), 2 for the
shift by max z and the division (our reading; the ADR gives only the formula). h_i covers what a
count of steps misses: the rounded d_i is off by up to u |d_i|, so exp(d_i) is off by a relative
u |d_i|, in the numerator and (weighted by p_j) in the sum.
exp_log_ulp = 2.0 [measured, then fixed]: the worst exp error seen on the RTX 4090, from a random sample
(ADR-0002, `utils/measure_exp_log_ulp.py`). propagated_i carries an input error dz through,
p_i (|dz_i| + sum_j p_j |dz_j|), without the leading p_i for log-softmax; it is 0 in S2, where
both sides get the same scores.

Worked example [exact]: S2 takes the softmax over n = n_ctx = 3 positions, so c_f = 4 + 3 + 2 = 9
and the margin is 2 (9 + h_i) u p_i, between 1.077e-6 p_i and 1.706e-6 p_i over the S2 draw; the
largest probability (0.978, h_i = 0.095) gets 1.061e-6. No stage
takes a softmax over 113 or 512 values (at n = 512, c_f would be 518), and no stage calls
the log-softmax margin.

### 2.3 AdamW update

    margin = 2 k u max|p|,    k = adamw_flops_k = 10 [choice]

k is a rough count of fp32 operations in one update; max|p| is the largest parameter before the
step, and every element gets the same margin. lr, betas, eps and weight decay do not enter.

Worked example [exact]: the S2 weight is 0.05 N(0, 1) over 128 x 512 elements, with largest
|p| = 0.2284. The margin is 20u x 0.2284 = 1.192e-6 x 0.2284 = 2.723e-7, which is 18.3 ulps of
0.2284. In general 20u|x| is between 10 and 20 ulps of x, since u|x| < ulp(x) <= 2u|x|.

`OpKind.EXACT` (margin 0, passes only at difference 0) exists, but no S2 case uses it.

### 2.4 Grading an op (`op_harness.check_op_case`, `MarginPolicy.grade`)

Each element's difference is divided by that element's probabilistic margin, so every S2 number
is in units of the margin (1.0 = the difference equals the margin):

- measured = max_i |fast_i - oracle_i| / margin_i; noise_ratio = 1 / measured.
- bug_ratio = the smallest, over the case's planted bugs (a missing 1/sqrt(d_head), a wrong beta2,
  ...), of max_i |bug_i - oracle_i| / margin_i.

First match decides (`MarginPolicy._outcome`): EXCEEDED if measured is non-finite or above the
deterministic bound; ASSUMPTION_VIOLATED if above the probabilistic one; TOO_TIGHT if
noise_ratio < 2; VACUOUS if bug_ratio < 10 or noise_ratio > 1000; else WITHIN (2, 10, 1000 are
[choice]): rounding must use 1/1000 to 1/2 of the margin, and every bug must exceed it 10 times.

CPU device, this machine [measured]:

| case | measured (margins) | noise_ratio | bug_ratio | outcome |
|---|---|---|---|---|
| attn_scores | 0.0362 | 27.6 | 1.03e5 | WITHIN |
| attn_out_proj | 0.0305 | 32.8 | 9.43e4 | WITHIN |
| attn_softmax | 0.136 | 7.36 | 7.59e6 | WITHIN |
| adamw_update | 0.301 | 3.32 | 839 | WITHIN |
| adamw_update_tiny_v | 0.0585 | 17.1 | 1.59e3 | WITHIN |
| adamw_update_step_5k | 0.326 | 3.07 | 839 | WITHIN |

The step-5000 AdamW case is the tightest: its noise_ratio of 3.07 is the closest to the TOO_TIGHT
line at 2.

## 3. S4: one step against fp64 (`app/stages/s4_one_step.py`)

For probe seeds 100 to 107 and check steps 1, 2, 10, 100, 1000, S4 runs one step from the same
state in the trainer, the eager trainer and fp64, and compares per element the loss, the logits (last
position, 3830 x 113 = 432,790 values), every gradient (not on CUDA-graph trainers, which do not
expose them) and every updated parameter. All S4 numbers are absolute. Worked examples
here are [measured]: probe seed 100, step 1, the CPU trainer as eager.

### 3.1 The bound (`core/numerics/arbiter.py`, `fp64_arbiter`)

For element i of one tensor:

    err_i    = |lane_i - ref64_i|
    N        = max_j |eager_j - ref64_j|       the eager trainer's largest error in this tensor
    bound_i  = factor * N + floor_i,           factor = arbiter_factor = 2 [choice]
    pass  if  worst_ratio = max_i err_i / bound_i <= 1

N is the tensor's largest eager error, not element i's own, because one element's error is a
single random draw: correct GPU code failed a per-element comparison at step 1000 with a largest
error of 4.0e-9 against the CPU's 3.1e-9 ([measured], quoted in `arbiter.py`).

Worked example, the loss: fp64 loss = 4.7337 (near ln 113 = 4.7274, the loss of a uniform guess).
floor = 2 ulp(4.7337) = 2 x 4.768e-7 = 9.537e-7. The CPU trainer's error is N = 6.705e-7, so
bound = 2 x 6.705e-7 + 9.537e-7 = 2.295e-6: a trainer passes if its loss is within 2.3e-6 of fp64.

### 3.2 Floors (`core/numerics/arbiter_floor.py`, `step_floors`)

The floor is k ulps of the *scale the tensor was computed at*, not of each element: an fp32
result is off by the rounding of its operands, so a near-zero element of a sum of large terms
is still off by about one ulp of the large terms. (A floor sized by each element's own ulp failed
correct GPU code by a factor of 1e9.)

| tensor | scale | k | worst seen (ulps) | k / worst |
|---|---|---|---|---|
| loss | its own max | 2 | 0.42 | 4.8 |
| logits | its own max abs | 16 | 5.9 | 2.7 |
| grad.* | g_max, the largest abs gradient of the step | 64 | 19 | 3.4 |
| param.* | p_max, the largest abs updated parameter | 256 | 66 | 3.9 |

k is a [choice] from a [measurement]: the worst eager_gpu-vs-CPU difference over 8 seeds, steps
1, 2, 10, 100 (`MarginPolicy` comment), raised to a power of two 2.7 to 4.8 times it.
`utils/measure_s4_floors.py` re-measures loss and logits against the fp64 step on the 4090: the
worst case is 1.28 ulps for loss and 9.64 for logits, so the constants (2 and 16) sit 1.6x and
1.7x above it, not the 2.7x or more stated here. Those are 8 probe seeds; with `--seeds 32` the
worst cases are 1.33 and 10.66 ([limitations](../limitations.md)). The table's loss and logits
figures (0.42 and 5.9) came from a different pairing and are not reproduced. The gradient and parameter rows are not
reproduced by any script: their floors also carry the gate-flip and Adam allowances computed in S4.

Worked floors:

| tensor | scale | ulp(scale) | floor = k ulp(scale) | added on top |
|---|---|---|---|---|
| loss | 4.7337 | 4.768e-7 | 9.537e-7 | |
| logits | 0.3903 | 2.980e-8 | 4.768e-7 | |
| grad.* | 5.423e-3 | 4.657e-10 | 2.980e-8 | 2 x flip (3.4) |
| param.* | 0.3496 | 2.980e-8 | 7.629e-6 | Adam allowance (3.3) |

### 3.3 The Adam allowance (parameters)

Adam divides the averaged gradient by the root of its averaged square plus eps, so the step size
barely depends on how large the gradient is: at step 1 the update is lr g / (|g| + eps), about
+-lr once |g| is well above eps. If a gradient element is pure rounding noise, two correct trainers
can step in opposite directions and end 2 lr apart. A parameter element therefore gets

    allowance_i = arbiter_adam_lr_factor * lr = 2 x 1e-3 = 2e-3        factor 2 [choice]
    if   |grad_i| <= arbiter_noise_grad_ulps * ulp(g_max)              8 ulps [choice]
    else allowance_i x min(1, flip_i / |grad_i|)   where flip_i > 0    (3.4)

Worked example: the noise threshold is 8 x 4.657e-10 = 3.725e-9; an element with the allowance has
floor 7.629e-6 + 2e-3 = 2.0076e-3. The threshold is below eps = 1e-8, so at step 1 a gradient at it
moves by at most lr x 3.7e-9 / (3.7e-9 + 1e-8), about 0.27 lr. Weight decay, betas and eps get no
term: fp64 applies them, and a trainer's rounding of them falls under k_param.

At this step 206,684 of 227,313 parameter elements (91%) get the allowance, nearly all through
flip_i > 0, and 2 lr covers the whole step-1 update of about lr (section 5).

### 3.4 ReLU gate-flip allowance (`app/stages/_s4_kink.py`, `flip_allowance`)

A ReLU input ("pre-activation") very close to 0 may be positive in one trainer and negative in
another. The gate then flips, and the gradient changes by that sample's whole upstream gradient,
far more than an ulp. `flip_allowance` measures that change in fp64:

    tau     = arbiter_kink_ulps * ulp(max|pre|)          arbiter_kink_ulps = 64 [choice, not measured]
    near    = the samples with any |pre| < tau           (any layer, position or unit)
    flip_g  = sum over near samples of |grad_g(gates flipped) - grad_g(as is)| / n_train
    gradient floor_g += arbiter_flip_factor * flip_g     arbiter_flip_factor = 2 [choice]

"Gates flipped" negates every pre-activation of that sample with |pre| < tau. Dividing by
n_train = 3830 matches the loss, a full-batch mean. Summing per sample stops changes in different
samples from cancelling; the factor 2 gives headroom to a trainer that lands on the allowance.

Worked example: max|pre| = 0.4510, ulp = 2.980e-8, tau = 64 x 2.980e-8 = 1.907e-6. 88 of the
3830 samples have a gate within tau. The allowance is nonzero on all 16 gradient tensors; its
largest element is 5.684e-5, so that element's floor becomes 2.980e-8 + 2 x 5.684e-5 = 1.137e-4,
2% of g_max.

## 4. Trainer pairs (`pair_arbiter`)

S4 also compares every pair of trainers A, B directly, with the eager trainer used only for the noise
level:

    N        = max_j |eager_j - ref64_j|
    diff_i   = |A_i - B_i|
    bound_i  = 2 * factor * N + 2 * floor_i  =  4 N + 2 floor_i
    pass  if  max_i diff_i / bound_i <= 1

Reason (`pair_arbiter` docstring): each correct trainer is within factor N + floor of fp64, so two are
within twice that. N never comes from A or B, since a faulty trainer would widen its own bound. The
code doubles both terms (noise = 2N, bound = factor * noise + 2 floor). In
the report row, `err_fast` is the largest diff_i and `err_eager` is 2N.

Worked example, the logits: N = 2.924e-7 and floor = 4.768e-7, so the pair bound is
4 x 2.924e-7 + 2 x 4.768e-7 = 2.123e-6, against 2 x 2.924e-7 + 4.768e-7 = 1.062e-6 for one trainer
against fp64.

The bound is the same for all 6 pairs of the 4 trainers. Each trainer's S4 compares it with every other
trainer in the run (same eager, fp64 and floors), so each pair is graded once from each side;
gradients only when both trainers expose them.

A failing pair fails both verdicts when the two trainers have the same role. When a reference is paired
with a trainer under test, only the trainer under test is failed; the reference's row keeps the
measured ratio and names the pair, so a broken user trainer does not turn `cpu` red.

## 5. Known limits, found while checking this note

- **A near gate widens many limits** (3.3): flip_i > 0 grants a share of the Adam allowance, and one
  near gate moves every gradient a little; at seed 100, step 1 a trainer that skips the update passes 12 of 16 parameter tensors. S4 still fails the trainer as a whole (worst ratio above 1);
  `tests/unit/test_s4_detection_floor.py` pins that for an lr cut to 1% (a spec refuses lr 0).
- **The pair bound counts both floors** (4): two correct lanes differ by at most
  `2 * factor * noise + 2 * floor`, as the triangle inequality gives.
- **The S4 factor** is read per call from `MarginPolicy()`, not frozen at import; the S2 and S4
  stages still build their own default `MarginPolicy()`, so a varied policy does not reach them.
- **ADR-0002's Decision** now says k ulps of the tensor's scale, as the code does (3.2).

## 6. Every constant and where it comes from

`MarginPolicy` fields:

| field | value | label | unit | role |
|---|---|---|---|---|
| alpha | 0.01 | choice | probability | failure probability of the probabilistic bound; in (0, 1) |
| unit_roundoff | 2^-24 | exact | relative | fp32 u |
| adamw_flops_k | 10 | choice | count | fp32 operations per AdamW update (2.3) |
| exp_log_ulp | 2.0 | measured, then fixed | ulps | worst exp/log error, in c_f (2.2) |
| arbiter_factor | 2.0 | choice | multiple of N | a trainer may have this times eager's error (3.1) |
| arbiter_k_loss, _logits, _grad, _param | 2, 16, 64, 256 | choice from a measurement | ulps of the scale | S4 floors (3.2) |
| arbiter_noise_grad_ulps | 8.0 | choice | ulps of g_max | a smaller gradient is rounding noise (3.3) |
| arbiter_adam_lr_factor | 2.0 | choice | multiple of lr | Adam allowance (3.3) |
| arbiter_kink_ulps | 64.0 | choice, not measured | ulps of max abs pre | gate-flip threshold tau (3.4) |
| arbiter_flip_factor | 2.0 | choice | multiple of flip | headroom over the flip allowance (3.4) |
| min_bug_ratio, min_noise_ratio, max_noise_ratio | 10, 2, 1000 | choice | margins | S2 outcome thresholds (2.4) |

Other constants, all [choice]: the S2 batch 64, the 4 softmax heads, the AdamW case at step 5
(`op_harness.py`), the S4 check steps and the probe seeds (`s4_one_step.CHECK_STEPS`, `SeedPlan`).

## Reproduce

From the repo root, on the CPU, in about a minute:

    PYTHONSAFEPATH=1 .venv/bin/python -I utils/margins_numbers.py

It calls `build_op_cases`/`check_op_case` (S2) and the fp64 reference, the CPU trainer,
`flip_allowance`, `step_floors` and `fp64_arbiter` (S4, seed 100, step 1). The S4 values are one
seed at one step: quote them as an example, not as a typical floor.
