# Goal: certify that CUDA-graph trainers compute the same training as CPU and eager GPU (PRD-001)
Status: accepted
## Problem in context
A trainer that captures its training step in a CUDA graph is easy to get subtly wrong. A missed weight decay, a wrong second-moment constant or a stale step counter still produce a learning curve that looks normal. This harness checks whether CUDA-graph trainers compute the same training as CPU and eager GPU trainers. The four trainers are CPU, eager GPU, CUDA graph and vectorized CUDA graph.
## Evidence and terms
Terms: parity is a bit-identical result. Similarity is a difference within a limit that is derived from the arithmetic and never tuned. Two trainers have the same arithmetic when implementation (capturing or batching a step makes a different one), device and matmul precision are equal. No two of the four trainers therefore share it: parity covers reruns and same-arithmetic variants, and the four are compared by error limit. A trainer is one trainer configuration under test. A vectorized trainer trains several seeds in one captured step. The upstream repo is the code the trainers are copied from, unchanged. A stage is one check. A verdict is the outcome of one stage for one trainer and is one of pass, fail, skipped because an earlier stage is red, or not applicable (red means failed; later stages still run for a trainer after a pass or a not-applicable verdict). A metric window is the run of steps between two recorded metric rows, and a host synchronisation is any point inside it where the host waits for the GPU. The reference is the independent arithmetic a trainer is compared with. A planted fault is a known defect that a trainer is told to contain.
## Why the obvious alternative was rejected
The obvious basis is a benchmark that times trainers and compares loss at the end. It was rejected for two reasons. Equal final loss does not show equal training. And a timing reported for an unverified trainer tends to be quoted without that caveat.
## Scope and non-goals
The harness certifies trainers of one task family only: modular addition on a small transformer, on the train and test split the upstream repo makes, with one fixed specification (prime 113, width 128, 4 heads, MLP 512) for every certification run; the planted-fault command uses a smaller model of the same task. A different workload (another objective, dataset or graders) is out of scope until a new PRD adds it. Other non-goals: a verdict on a full training run, ranking trainers, and presenting a speedup as certified without its certifying verdicts (an uncertified `cgeval bench` report is labelled a speed guide, ADR-0007).
## Requirements
- FR-1 (MUST): one command runs the CPU part of the certification with no GPU and reports a verdict for every stage it ran. AC-1.1: on a machine with no GPU the command writes one verdict per stage the CPU part owes; a stage that did not run is shown as skipped or not applicable, never left out.
- FR-2 (MUST): the workload is a single task family, stated explicitly. AC-2.1: every backend trains modular addition on a small transformer, on the train and test split the upstream repo makes, and every certification run, CPU or GPU, uses the one specification named under Scope.
- FR-9 (MUST): a bit-parity matrix shows, for every trainer against its own rerun and every pair with the same arithmetic, whether metrics, final weights and optimizer state are bit-identical. AC-9.1: a one-ULP difference where parity is owed fails the cell and names the tensor and seed; a pair that does not owe parity is marked so and never shown as passing, and a pair that owes it is never marked so.
- FR-10 (MUST): an error-limit matrix grades every pair of the four trainers on loss, logits, gradients where exposed, weights and optimizer state, one step from the same start at each checked step, as difference divided by derived limit. AC-10.1: a ratio above 1 fails the cell; a missing pair or an ungraded tensor is shown as such.
- FR-11 (SHOULD): a user adds their own trainer and certifies it the same way. AC-11.1: a trainer registered from outside the repository receives verdicts from the same stages.
- FR-12 (MUST): `cgeval bench` reports the step speed of a trainer against an eager baseline. AC-12.1: the report gives the trainer's speed and the baseline's. When a number is withheld: FR-26.
### Correctness
- FR-13 (MUST): the reference is an eager oracle sharing no forward or backward code with the fast arithmetic, plus an fp64 step reference as per-step arbiter. AC: oracle tests pass; a trainer with the oracle's arithmetic key matches it bit for bit.
- FR-14 (MUST): trainer pairs with equal arithmetic keys are compared bit for bit; pairs with different keys only against a margin. AC: a one-ULP difference between same-key trainers fails; different keys cannot be paired bitwise.
- FR-15 (MUST): per-operation and per-step margins are derived from the operation, never tuned; each is graded within, exceeded, too tight, vacuous or assumption violated. AC: a fault scaling small elements to zero is caught by the per-element floor.
- FR-16 (MUST): every similarity limit is placed between a measured noise floor and a measured detection floor, and the test records both.
- FR-17 (MUST): the parity checks cover same-key trainers, a lone trainer rerun against itself, seed isolation inside a batch, the CPU rerun in calibration, and pinned source excerpts. AC: each fails on a planted difference.
- FR-18 (MUST): a fixed list of planted faults is injected from outside the trainers and reported as killed, survived or not run. AC: a surviving fault makes the planted-fault command exit 1; a fault not run is never counted as killed.
- FR-19 (MUST): full training runs carry no margins, loss limits, PASS or FAIL; a person runs the full-run comparison and judges it. AC: no certification stage reads a full run.
- FR-20 (MUST): seeds of one batch are checked for leakage with the upstream grader, unchanged: after one seed is swapped, every other seed stays bit-identical, and a failure fails S3. AC: a FAIL from the grader fails S3.
- FR-21 (MUST): `cgeval full-run` describes each trainer against the eager GPU trainer, paired by seed: the max ULP for a same-key trainer, otherwise the mean difference and the source's Wilcoxon p-value of test loss, test accuracy and total weight norm. AC: the output is a description only, with no pass or fail word, and never compares the train loss.
- FR-22 (MUST): the fast arithmetic (forward, `vmap(grad)`, eval builders and the in-place AdamW step) is the upstream code copied byte for byte and pinned by hash; only the names around it are new. AC: the pin check fails when an excerpt differs from its source.
- FR-23 (SHOULD): the Fourier readout counts the embedding's number rows only; the `=` token row after the p numbers is dropped. AC: a readout test fixes that endpoint.
### GPU certification and speed
- FR-24 (MUST): the preflight refuses an unfit machine and names the condition, the expected value and the found value; after a failed preflight no per-trainer stage trains anything.
- FR-25 (MUST): the SM clock is locked for every GPU stage when a clock is requested, the lock is verified against the card, a card another process computes on is refused, and the clock is reset on every exit path.
- FR-26 (MUST): a speed number quoted with `--certified` requires the certifying verdicts; the correctness stages of both trainers must be green. A throttled card also withholds the number. AC-26.1: a trainer with a red stage gets no number and the message names the stage.
- FR-27 (MUST): every reported number carries sample size, interval and method.
- FR-28 (MUST): the seed-batched trainer's kept rows land on the same step labels as other trainers'.
- FR-29 (SHOULD): a trainer the build cannot run is refused by name.
- NFR-1: zero host synchronisations in a metric window of a graph trainer.
### Reproducible results
- FR-30 (MUST): a run writes one directory of plain files, and a reader never sees an incomplete one.
- FR-31 (MUST): the results file is a validated record with a committed schema that tests compare to the model.
- FR-32 (MUST): the exit status is 1 when results hold a failed verdict, otherwise 0.
- FR-33 (MUST): the CPU path runs end to end without a GPU or the upstream repo; pinned excerpts are verified when the source is reachable.
- FR-35 (SHOULD): every claim in the README is backed by a command or file in the repository; licences of models, corpora and dependencies are listed.
## Success metrics
The objective is met only when every metric here is at its target. SM-4: largest bit difference where parity is owed, target 0 ULP. SM-5: largest difference divided by derived limit over all trainer pairs, target at most 1.0. SM-2: planted faults the CPU build can run that are not run or that no stage catches, target 0. SM-3: the same for faults that need a GPU, on the GPU build, target 0. SM-1: speed numbers quoted with `--certified` for a trainer with a red stage, target 0. A missed target is resolved by fixing the trainer or the check, never by loosening a limit.
## Related documents
Decisions in docs/decisions/; method notes in docs/method/; error-limit derivations in docs/theory/.
Requirements by decision: ADR-0001 FR-13; ADR-0002 FR-15, 16; ADR-0005 FR-29, 30, 31; ADR-0007 FR-26; ADR-0009 FR-25, 28; ADR-0012 FR-18; ADR-0015 FR-14, 17, 20; ADR-0021 FR-19, 21.
