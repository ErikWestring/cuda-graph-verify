# ADR-0015: Parity means bit-identical; a check within a tolerance is a similarity check
Status: accepted
Type: definition (every parity and similarity check is named by it).

## Context and problem statement
The harness compares code and results in two different ways: some comparisons must give the same bits, others only the same answer within a chosen limit. Calling both "parity" hides which claim a test makes. And a tolerance slipped in where the bits should match lets a real defect through. The words have to follow what the claim is, not how close the numbers happened to land.

## Considered options
- **Parity for any agreement check** -- one word for everything; wins if no check ever needed exact bits.
- **Parity for bit-identical results, similarity for results within a chosen tolerance** -- each test states its claim; wins if the two claims are kept apart in tests, reports and docs.
- **A tolerance of zero as the parity rule** -- one mechanism; wins if a zero tolerance could be told from a loosened one.

## Decision
We will call a check parity only when the two sides must be bit-identical, and call every check graded within a tolerance a similarity check. Code copied from the reference trainer is held to parity by hash, never reimplemented. Code lines are identical to the pinned source; the hash covers code lines taken without comments and docstrings; in this repo the hash check is an integrity check on the pasted files, and the live source comparison runs only when `CGEVAL_SOURCE_REPO` is set.

## Consequences
**Positive:**
- A parity failure is a defect, never noise, and no tolerance can hide it.
- A reader knows from the name which claim a test makes.
- Each tolerance in a similarity check is a choice recorded in the open.

**Negative:**
- No test or doc may call a tolerance check "parity".
- Two names to keep apart in every report and test file.

**Neutral:**
- The parity checks are the pinned source excerpts (docs/method/pinned_source_excerpts.md) and the five rules below.

## Which pairs owe bit equality
Each trainer carries an arithmetic key of implementation, device and matmul precision; equal keys mean the same kernels in the same order. Trainers with equal keys are compared bit for bit. Trainers with different keys are compared only against a margin: derived from the operation for one step (ADR-0002), described rather than graded for a full run (ADR-0021). A new trainer is classified by giving it a key, never by loosening a tolerance. The key must describe the arithmetic completely: a missing field would demand bit equality of trainers that cannot give it.

## Same-key trainers match bit for bit in S3
S3 passes only when the worst ULP distance between a trainer and each same-key partner is zero over every metric window, the final parameters and the AdamW moments, which logged norms can hide. A one-ULP difference fails; the report names the tensor and seed. Final states are kept for every seed. The report shows each comparison as one cell of a bit-parity matrix, with metrics, final weights and optimizer state apart; a pair of different keys is marked as not owing parity and is never shown as passing.

## Every trainer is rerun against itself
Every trainer is trained a second time on the same seeds, whether or not it has a same-key partner, and the repeat must match the first run bit for bit: a trainer that cannot repeat itself has no claim to equal anything else, and a matching partner does not prove repeatability. This adds one training run per trainer to the stage; a legitimately nondeterministic trainer must be declared with a role that skips S3.

## Seeds of one batch must not influence each other
A trainer trains many seeds in one batch. The upstream repo's leakage grader is used unchanged: after one seed is swapped, every other seed must stay bit-identical, and a failure fails S3. The grader is a pinned excerpt held to parity by hash of its code lines. Batched numeric noise alone is only a warning, so a small leak hidden as noise can pass with that warning.

## The CPU rerun in calibration is bit-identical
Calibration reruns the CPU trainer on the calibration seeds and fails unless the rerun is bit-identical, because every later limit is measured against that reference. A platform with nondeterministic CPU kernels cannot calibrate and is reported, not tuned around.

## Confirmation
`uv run pytest -q tests/contract/test_source_excerpts.py tests/unit/test_stage_s3.py tests/unit/test_stage_s1.py tests/unit/test_ports.py`.
Pinned by `tests/unit/test_stage_s3.py::test_same_key_pair_that_differs_by_one_ulp_fails`, `::test_a_lane_with_a_matching_partner_is_still_rerun_and_fails_when_it_cannot_repeat` and `::test_a_lane_whose_canary_swap_moves_other_seeds_fails`.
