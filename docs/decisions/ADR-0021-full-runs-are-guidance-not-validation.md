# ADR-0021: Training runs are guidance for the reader, not validation
Status: accepted
Supersedes: ADR-0003
Type: method (what counts as validation; the method note and the README follow from it).

## Context and problem statement
Training is chaotic: two runs that differ in one rounding diverge, and the gap grows with the step count. A full run on one arithmetic cannot be made to match a full run on another to any exact margin or loss limit. ADR-0003 graded full-run drift as equivalence to an A/A control and issued PASS, FAIL or INCONCLUSIVE. That put a verdict on a quantity with no stable limit. The verdict said more than the evidence could hold.

## Considered options
- **Keep the A/A equivalence test (ADR-0003)** -- a verdict per run; wins if full-run spread were stable enough to fix a margin before the candidate is seen.
- **Drop full runs** -- nothing to misread; wins if a reader had no use for a whole-run picture.
- **Keep full runs as a descriptive report with no verdict, and validate only by bit-exact parity and error-margin tests** -- every verdict rests on a quantity that has an exact or derived limit; wins if the reader can judge a plain description of a run.
- **Add the source's directional final-scalar check as the only full-run verdict** -- catches a one-sided shift that parity tests miss; rejected because a verdict on a chaotic run still claims more than the evidence, and a run with fewer than 8 seeds can never FAIL it.

## Decision
We will validate with bit-exact parity tests (ADR-0015) and error-margin tests on single operations and single steps, which exist to find a severely broken trainer. A full training run is not a certification stage: `cgeval full-run` prints it for a person to judge (no certification stage trains a full run; the learning-rate look is a manual method in `docs/method/judging_full_runs.md`): it carries no PASS, FAIL or INCONCLUSIVE, not even a directional one: the source's final-scalar rule (`final_drift.py`) is not run as a verdict. The command describes the run instead: how many seeds memorized and grokked in the trainer and in eager GPU, at which steps, the final-scalar differences and the Wilcoxon reads as numbers, and whether the medians and the spread look sane. The reader judges it by hand ([how to judge a full run](../method/judging_full_runs.md)). Train loss is never tested: it falls to rounding noise after memorization and is not parity.

## Consequences
**Positive:**
- No verdict claims more than its evidence: exact where a limit is exact, measured where it is measured, a plain description where neither holds.
- No A/A arm, no margin file and no margin hash to keep, and the cost of a second set of seeds go away.

**Negative:**
- A one-sided shift of the final scalars is not flagged by the tool; a reader must see it in the description, and a fault that shows only over many steps is caught by no verdict.

**Neutral:**
- The Wilcoxon and bootstrap numbers of the old tier stay in the command's output as description, never as a verdict.
## Confirmation
`uv run pytest -q tests/unit/test_full_run.py` (the comparison emits numbers only: no pass or fail word for a training run)
