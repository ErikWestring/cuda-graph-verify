# How parity and similarity runs are made, why they matter, and what a run's output proves

Definitions: ADR-0015. Limit method: ADR-0002. Every number below was measured in a run in this repo; where a limit is not derived, the text says so.

## 1. Two kinds of check

| Kind | Rule | What it needs |
|---|---|---|
| PARITY | The two sides are bit-identical: 0 ULP, or the pasted code hashes to the pinned source. | No limit. Any difference fails. |
| SIMILARITY | The two sides differ by no more than a limit. | A limit that comes from measurement. |

Parity checks in this repo:
- Verbatim `_src_*` excerpts ([pinned_source_excerpts.md](pinned_source_excerpts.md)): the pasted region's sha256 equals the manifest, and the manifest equals the pinned reference-trainer commit (this note, ADR-0015).
- S3 same-key trainers, a lone trainer rerun against itself, seed isolation, and the S1 CPU rerun (ADR-0015).

Similarity checks: S2 per-op, S4 one step, the forward check, and vectorized-vs-eager. Their results are never bit-identical by construction (different kernels, different summation order), so asking for "equal" makes no sense for them.

## 2. How a parity run is made

1. Take the real code on both sides. No fake model, no stub: the oracle is the real TransformerLens model and the subject is the real backend.
2. For excerpts, hash the pasted region and compare with the manifest, then compare the manifest with the file at the pinned commit. This runs when you set `CGEVAL_SOURCE_REPO`; `check.sh` leaves it unset, and the comparison is skipped.
3. For runs, give both sides the same key, spec and data, then compare every metric, final parameter and optimizer moment in ULP. Any non-zero ULP fails.
4. Prove the check can fail: each check has 5 passing and 5 failing cases, the failing ones plant a fault in real torch code (a shifted seed, an optimizer that never steps, a nudged weight).

Measured output: the excerpt contract suite gave 70 passed against the pinned source; the ADR confirmation suites gave 121 passed.

## 3. How a similarity run is made, and how its limit was reached

Method (ADR-0002), applied in order:

1. **Noise floor.** Run the check on many legitimate configurations that vary seed, shape and input, and record the largest difference. Forward check: 360 configs (6 shapes x 20 seeds x 3 token sets); the largest |fast - oracle| was 3.576e-7 on logits up to 1.667.
2. **Detection floor.** Plant one fault and shrink it geometrically until the result stops moving. Forward check: a softmax scaled by 1e-5 moved the logits by 2.3e-6, and a 1e-6 nudge to one weight moved them by 3.7e-6.
3. **Place the limit between the two**, and write both numbers in the test docstring. A limit with no gap between the floors means the check cannot tell good from bad.

We got it wrong first. It's kept here because it shows the failure modes:
- A hand-picked `atol=1e-5` for the forward check sat 28x above the noise floor, so faults below it went unseen. A "4 x noise floor" replacement was also invented, with no argument for the 4. Neither was accepted; the forward limit is now a derived bound (section 6a).
- The vectorized check used `rtol=1e-4, atol=1e-5`. The measured noise was 4.8e-6, so headroom was about 2x, and a 1% change to an optimizer setting was not detected.
- A relative-L2 metric for the vectorized check was unsound: near-zero tensors made even clean runs read about 0.5-0.6.
- An absolute metric on `params_after` is dominated by the parameter's magnitude, not by the fault.

### What the S4 limit catches

`scripts/measure_s4_detection_floor.py` builds the lane under test with one AdamW setting off by a relative size and reads S4's worst error/bound (it fails above 1). Measured on CPU at p=113, probe seed 100, check steps 1, 2, 10 and 100; for the betas the size applies to 1 - beta.

| Setting | No error | 0.1% | 1% | 10% |
|---|---|---|---|---|
| lr | 0.292 | 0.292 | **2.29** | **22.9** |
| weight_decay | 0.292 | 0.292 | 0.474 | **4.73** |
| eps | 0.292 | 0.292 | 0.367 | **2.97** |
| beta1 | 0.292 | 0.292 | 0.926 | **8.51** |
| beta2 | 0.292 | 0.292 | 0.571 | **5.54** |

Bold fails. So S4 catches a 1% learning-rate error but passes a 1% error in the other four. The limit is a rounding limit with constants measured on correct code and is not tightened to catch them; read an S4 pass as saying nothing about optimizer errors of that size. The table is one seed and the first 100 steps. A second run over probe seeds 100 and 101 and check steps up to 1000 (`--steps 1000 --seeds 2 --deltas 0 0.01 0.1`) gave the same verdicts: the noise floor rose to 0.5, and the 10% rows read within 3% of the table. Check steps after 1000 are not covered.

S4 is far sharper on state than on optimizer settings. With the largest element of the first weight tensor off before the step (`--settings one_weight`, one seed, 100 steps), a relative error of 1e-4 fails (error/bound 6.21) and 1e-5 passes (0.628). With the first layer's attention pattern scaled by 1 + delta inside the step (`--settings softmax`, one seed, 100 steps), 1e-4 reads 702, 1e-5 fails at 10.3 and 1e-6 passes at 0.99, just under the limit; 1e-7 reads 0.5 and 1e-8 is back at the noise floor 0.292. So S4 catches a scaled operation of about 1e-5 and larger, the same order as the forward check (section 6a).

## 4. Why they matter

- Parity gives a claim that cannot be argued with: this code is the source code. It is the only evidence that this repo runs the verified reference-trainer logic.
- Similarity is the only evidence for the parts that must differ (CUDA graphs, vectorization). If its limit is too loose, a real regression passes; too tight, good code fails and people learn to ignore red.
- The two together separate "unchanged" from "changed, but equivalent within a measured error".

## 5. What a run's output can and cannot show

Real examples:

| Output | Meaning | What it does not show |
|---|---|---|
| 70 excerpt checks pass | The pasted code lines are identical to the pinned commit; comments and docstrings with local tracker ids were scrubbed and the hash covers code lines taken without comments and docstrings. Without `CGEVAL_SOURCE_REPO` this is only an integrity check on the pasted files; the live source comparison runs only when it is set. | That cgeval's own tests match the reference trainer's tests; those are not hash-compared. |
| Forward noise 3.576e-7 | float32 rounding spread over the 360 sampled configs. | That an unsampled shape stays under it. |
| fp64 arbiter on forward logits: good code worst ratio 315.7 (a one-off measurement; no committed test reproduces it) | The arbiter is wrong for end-to-end logits (it grades one-step tensors, S4). The check passed on a result a limit-based check would also accept. | Nothing about the forward code; it is a reason not to use that grader here. |

Rules for reading a result:
- A PARITY pass means identical. A SIMILARITY pass means "within the limit", never "equal".
- A SIMILARITY fail on good code means the limit is below the noise floor. Re-measure; do not widen by hand.
- A pass only counts if the same check fails on planted faults of the expected size.

## 6. Weaknesses to keep in mind when applying a limit

A margin between the floors is necessary but not enough. Failure modes seen or expected:
1. **Unsampled variation.** The noise floor covers only the sampled configs. A new shape, depth, sequence length, dtype, GPU or kernel version can exceed it. Re-measure after any such change.
2. **Scale dependence.** An absolute limit measured on logits up to 1.7 does not transfer to larger magnitudes. Scale by the reference magnitude, using a rounding-based heuristic (float32 unit roundoff 2^-24 times accumulated reduction length) checked against measured configurations.
3. **Hardware non-determinism.** CPU reruns are 0 ULP; GPU atomics and library autotuning can change summation order. Measure on the hardware used (4090 only).
4. **The detection floor is per fault kind.** A softmax scale and a weight nudge have different floors. A fault of a kind nobody planted can sit below the limit unseen.
5. **Faults that cancel.** Two errors can offset. Planting single faults does not test that.
6. **Fixed seeds hide spread.** A pass at seeds 0-4 does not bound seed 5. Vary the seeds in the noise run.
7. **Training amplifies.** Over many steps small differences grow (the short-run onset spread was about 23-24 steps). Limits measured for one step do not apply to a trajectory.
8. **Vacuous passes.** No grokked seed, constant series, or an empty comparison all pass or abstain without testing anything. Check the message, not just the colour.
9. **Regime mismatch.** Limits are measured on the Nanda spec (p=113, d_model=128); results from any other regime do not carry over.
10. **Limits go stale.** Code, spec or dependency changes move the floors. The limit is a measurement, not a constant.

## 6a. The two forward levels, and a hidden tolerance we found

The forward check has two levels (`tests/unit/test_similarity_forward_real.py`):
- **Loose level** gamma_n * max|logit|, gamma_n = n*u/(1-n*u), u = 2^-24. It is a heuristic, not a proven forward error bound. For shape (1,32,4,64) it is 7.5e-6.
- **Reasonable (probabilistic) level** lambda * sqrt(n) * u * max|logit| (the Higham and Mary 2019 form), lambda = 6, also a heuristic here. Their probability 1 - 2n*exp(-18) is for one inner product under independent mean-zero rounding errors; 2n*exp(-18) is under 2e-5 for the shapes tested. For the same shape it is 2.8e-6, about 8x the measured noise 3.6e-7.
- A softmax scale of 1e-5 moves the logits by 2.3e-6 (below both), 2e-5 by 4.4e-6 (caught by the probabilistic level only), 3e-5 by 6.6e-6, 5e-5 by 1.1e-5 (above both). The test pins the 2e-5 case.
- Weakness of the probabilistic level: it is not a guarantee. No union bound over the output elements is taken, so there is no stated failure probability per run; a failure there means re-check against the loose level before calling it a fault.
- Hidden tolerance found: `torch.allclose` adds `rtol=1e-5` times |expected| by default. With rtol, the 2e-5 fault passed the probabilistic level because the extra 1e-5 relative term widened it. All forward comparisons now pass `rtol=0.0`. Any other test in the repo that calls `allclose` with only `atol` carries the same hidden term and needs a check.

## 7. Open items
- Forward limit: now the heuristic gamma_n * max|logit| (6.8e-6 to 1.8e-5 for the five shapes in the test; 10 tests pass). That is about 19x to 50x above the measured noise 3.6e-7, so it has not failed good code in the measured configurations but misses faults below about 1e-5; the planted faults (1e-3) sit above it.
- Vectorized step (done, 10 tests pass): loss relative and gradients normwise (max over all tensors) use the heuristic limit gamma_n with n = 2*(5*d_model + d_mlp) + 2*d_model + n_train. Measured noise on 32 good states: loss 4.8e-7, normwise gradient 1.1e-6; a softmax scale of 1e-3 gives 4.2e-5 and 0.19. A per-tensor gradient metric is unsound: clean code read 3.5, above the fault's 0.38, because of near-zero tensors. Updated parameters have no derivable bound (Adam amplifies noise on near-zero gradients); the limit is the measured 4.8e-6 rounded up to 1e-5, and a 1% optimizer-setting change goes undetected.
- Where the S2 and S4 limits come from (they live in product code, not the tests; training runs have no limit): S2 per-op margins are derived from rounding-error bounds (ADR-0002, `MarginPolicy`, exp/log ULP 2.0 measured on the 4090). S4 uses the fp64 arbiter ([formula](../theory/margins.md)); its constants are chosen or measured, not derived (weakness: fast may have twice eager's error). S6 has no limits: see section 8.

## 8. Full runs are guidance, not validation (ADR-0021)
Training is chaotic: two full runs on different arithmetic diverge, so a full run has no exact margin and no loss limit. Validation is bit-exact parity tests plus the error-margin tests on single operations and steps (S2, S4), which exist to find a severely broken trainer. A short run (S5) and a full run (S6) are soft checks: they write a description and no PASS or FAIL; the reader judges them ([how to look at the short run](judging_full_runs.md#the-learning-rate-look-a-sanity-check)). Read it for these points: did every seed grok in both GPU trainers (cgvec and cudagraph), at which steps, and do the medians and the spread look sane. A same-key trainer has its max ULP against the baseline reported there; its bit equality is graded by S3, where it is parity.

Why a short run does not decide (the S5 stage was retired for this reason): with eager GPU trainers at p=113 (2000 steps, 4 seeds, metrics every 100 steps), a learning rate 50% too high left every compared phase step where it was, because an onset is only seen to the nearest logged step.

### The late-onset weight-decay case

`wd_off_after_5k` is killed in the kill matrix by the per-operation check (S2): the AdamW step with weight decay off differs from the oracle by far more than the margin. No pinned backend can switch weight decay off mid-run, because the backends are verbatim source excerpts ([note](pinned_source_excerpts.md)), so the late onset itself is not run end to end. A unit test (`test_a_drift_that_starts_late_in_the_run_is_still_drift`) shows the old S6 grader flagged a synthetic late-onset gap. Full runs do not decide anything (see above), so a real weight-decay cut would show only in the full-run report.

## 9. What the p=113 run measures, and what it does not
The question is whether the CPU, eager GPU, cudagraph and cgvec trainers give the same results. The run measures how far apart they are and whether that distance is within the limit for "equal". Grokking is not a goal and is not graded: a run that never groks is no failure.

1. **Error levels, not training outcomes.** Each stage reports the distance between trainers in its own unit (ULP in S3, error over the fp64 arbiter bound in S4). A short run is enough for that, so the p=113 run uses 1000 steps and 8 seeds (8 is the floor: the S3 leakage canary replaces trainer 7). Training for 5000 steps was priced at over 4 h of CPU for no extra error information.
2. **The limit for "equal" comes from the noise.** Run enough seeds to estimate the noise floor of two correct implementations (the A/A control, ADR-0003), and place the limit above that floor and below the smallest planted fault, as in section 3. A limit chosen by hand (the trainer-coupling tolerances of 1e-4 and 1e-3, the per-element ulp floor in S4) is a guess until it is measured; measuring them is open work.
3. **Speed-ups are a separate, later run.** Only after the trainers are equal within the limit are the full GPU runs made, on many seeds, to compare throughput. A speed-up between trainers that are not equal means nothing.
4. **A CPU run saves a checkpoint every 5 minutes** (`--checkpoint-every-min 5`), so a killed run resumes each seed instead of restarting.
