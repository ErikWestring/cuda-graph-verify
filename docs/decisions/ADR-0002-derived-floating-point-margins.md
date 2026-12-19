# ADR-0002: Floating-point margins derived from the operation, graded per element by an fp64 arbiter
Status: accepted

## Context and problem statement
Trainers with different arithmetic cannot agree bit for bit, so a margin must decide what counts as the same. A margin tuned until the trainers pass proves nothing. One so loose that a real defect fits inside it is just as bad. The margin must follow from the operation, its length and its operands, and a margin that cannot tell a defect from rounding must be reported as such. A fitted tolerance would win only if no error analysis existed for the operations.

## Considered options
- **One relative tolerance for every operation** -- simple; wins if every operation rounded alike.
- **Tolerances fitted from observed differences** -- always passes; wins if the aim were to avoid failures rather than to detect defects.
- **Margins derived from published rounding-error bounds per operation, plus a per-step comparison to an fp64 reference** -- a defect has a computable size against the margin; wins if each operation has a known bound.

## Decision
We will derive each operation's margin from its rounding-error bound and operands, with every chosen constant held in one policy object, and grade each operation as within, exceeded, too tight, vacuous or assumption violated. We will also grade each step per element: the fast trainer may have at most a fixed multiple of the eager trainer's error against the fp64 reference, plus a floor of k single-precision units in the last place of the scale the tensor was computed at (see Consequences).

## Consequences
**Positive:**
- A margin that is too tight or too loose to separate a defect from rounding is reported, not hidden.
- The floor is k fp32 ulps of the scale the tensor was computed at (loss, logits: own maximum; gradients: largest gradient; parameters: largest parameter, plus 2·lr where the gradient is rounding noise, since Adam turns noise into an lr-sized step). The floor is sized to the scale and not to each element's own ulp, because fp32 error follows the operands, not the result. k is held in the policy (`MarginPolicy.arbiter_k_*`: loss 2, logits 16, grad 64, param 256). A fault below k ulps of the scale is below fp32 noise; a larger one, including one that zeroes small elements, still fails (`test_arbiter.py`). Two more terms: (1) the eager error in the bound is the tensor's largest, not the element's own, because one element's eager error is a single draw of rounding noise; (2) a ReLU pre-activation within `arbiter_kink_ulps` (64) ulps of the largest one may flip its gate in one trainer, which costs that sample's whole gradient, not an ulp. The gradient floor adds `arbiter_flip_factor` (2) times the sum, over the samples with such a gate, of that sample's own gradient change, computed in fp64 (`_s4_kink.py`); the parameters it touches get the Adam allowance in proportion `min(1, flip / |gradient|)`. The planted-fault sweep checks the margin (`test_parity_s4_real.py`).
- The constants live in one policy object and tests vary them.

**Negative:**
- The probabilistic bound rests on assumptions about the rounding errors, and a violation falls back to the deterministic bound.
- Each new operation needs its own margin formula.
- The arbiter needs the same pre-step state in fp64, which adds second step of work to every graded step.

**Neutral:**
- Exact operations are graded as equal to zero difference, with no margin.

## Assumed constants
`MarginPolicy.exp_log_ulp = 2.0` is the assumed worst-case error of exp and log in ULPs; the margin's c_f is `2 exp_log_ulp + n + 2` (one ulp is up to 2u). To it each element adds `|d_i| + sum_j p_j |d_j|`, `d = z - max z`, for the rounding of that subtraction. A softmax margin compares two fp32 results, so its rounding term counts twice, once per side. `utils/measure_exp_log_ulp.py` checks the assumption; its measurements are in [exp and log error](../theory/exp_log_ulp.md).

## Every similarity limit is measured
A parity check needs no limit (ADR-0015); a similarity check does, and the limit must be a measurement, not a guess. Each limit is set from two measurements: the largest difference seen across many legitimate configurations (seeds, shapes, inputs, run order) and the smallest planted fault, swept from large to tiny, that still moves the result. The limit sits above the first and below the second. It is never a hand-chosen multiple: it is a rounding-based heuristic checked against the measured configurations, not a proven forward error bound for a network (for float32, gamma_n * max|reference| with gamma_n = n*u/(1-n*u), u = 2^-24, n the accumulated reduction length), or a source-verified tolerance reused unchanged. The test records both measured numbers, the limit and where the limit came from. Faults below the limit pass unseen. That is accepted, and stated. If there is no gap between the noise and the smallest caught fault, the check cannot tell them apart. Each check needs a measurement run first, and limits are re-measured when the code or spec regime changes. See docs/method/parity_and_similarity_runs.md.

## Confirmation
`uv run pytest -q -k "margin or arbiter"`; `uv run pytest -q tests/unit/test_similarity_forward_real.py` for the measured limits.
Pinned by `tests/unit/test_arbiter.py::test_eager_exactly_right_still_passes_when_fast_is_one_ulp_off`.
