# ADR-0003: Full-run drift graded as equivalence to an A/A control
Status: superseded by ADR-0021

## Context and problem statement
Training runs of the same trainer already differ from seed to seed. Finding no difference and then calling the candidate "the same" mistakes a weak test for equivalence. The allowed difference must come from how much two runs of the same algorithm on different arithmetic (CPU against GPU eager) differ, and it must be fixed before any candidate is looked at. Pairing by seed is only possible because both runs use the same seeds.

## Considered options
- **Test for a difference and accept the candidate if none is found** -- familiar; wins if the sample were large enough to make absence of evidence meaningful.
- **A fixed percentage margin chosen by hand** -- simple; wins if the metric's natural variation were known and constant.
- **Margins measured on an A/A arm, registered with a content hash before grading, then an equivalence test on the seed-paired difference** -- the margin is the noise floor; wins if an A/A arm can be run on the same seeds.

## Decision
We will measure margins on an A/A arm, write them out with their hash before any candidate is graded, and call a candidate equivalent when the equivalence interval lies inside the margin and drifting when the whole detection interval lies outside it. An endpoint without enough seeds that grokked in both runs is skipped, which caps the verdict at inconclusive unless another endpoint shows drift. A margin wider than the baseline's own across-seed spread of that metric (sample SD of its final value) separates nothing, so no margins are published and the stage is inconclusive (vacuity cap; the A/A limits record their seed count `n`, so the hash covers it).

## Consequences
**Positive:**
- Equivalence is claimed on evidence, and an underpowered run reports inconclusive rather than passing.
- The margin is recorded with its hash before any candidate is graded, so a later change is visible; nothing enforces it.
- Each verdict reports the smallest effect the run could have detected.

**Negative:**
- It needs an A/A arm, which costs another full set of seeds.
- The exact interval assumes the paired differences are symmetric.
- A run with few seeds is inconclusive more often then it is decisive.
- A fourth outcome exists: a trend whose equivalence interval lies inside the margin but excludes zero is reported as a trivial trend within the margin, not as drift.

**Neutral:**
- The interval levels are policy values, not constants of the method.
- The verdicts rest on the intervals alone. The Wilcoxon p-values in the appendix tier are
  Holm-adjusted over the trainer's metrics (`holm_adjust`; no stage calls it) and are
  reported next to the verdict, never the basis of the verdict.

## Confirmation
None: superseded by ADR-0021.
