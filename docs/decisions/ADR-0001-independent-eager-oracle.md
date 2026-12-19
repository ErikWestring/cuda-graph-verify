# ADR-0001: The reference is an eager oracle independent of the fast arithmetic
Status: accepted

## Context and problem statement
The fast trainers use a hand-rolled forward and optimiser step, with autograd for the backward. If the reference shared that code, a defect in it would appear on both sides and every comparison would pass. A verdict is only as good as the reference behind it. So the reference has to stay stable while the trainers change. The decision would flip if the fast trainers were replaced by a library whose own tests already cover their arithmetic.

## Considered options
- **Use the fast arithmetic on CPU as the reference** -- no second implementation; wins if the fast arithmetic were itself certified elsewhere.
- **Use an unpinned library model as the reference** -- independent by construction; wins if its kernels did not change with version.
- **Keep an eager oracle written separately from the fast arithmetic and share only the run specification and the data** -- independent, stable and in-tree; wins if two implementations can be kept in step by a per-operation check.

## Decision
We will grade every trainer against an eager oracle model and standard optimiser that share no forward or backward code with the fast arithmetic, and keep a separate fp64 step reference for the per-step arbiter. Trainers that carry the oracle's own arithmetic key are compared with it bit for bit; trainers with another key, including the graph trainers, are compared by the margins of ADR-0002 (the arithmetic key rule is in ADR-0015). The fp64 reference is the oracle's own step in double precision, so it is independent of the fast arithmetic but not of the oracle.

## Consequences
**Positive:**
- A bug in the fast arithmetic cannot hide by appearing in the reference too.
- The oracle changes only when the specification changes, so verdicts stay comparable across runs.
- Which trainers must match bitwise follows from the arithmetic key of ADR-0015.

**Negative:**
- Two implementations must be kept in step, and a shared misreading of the model would still pass.
- The oracle depends on a heavy model library, which the harness install for the CPU path as well.
- The independence claim is checked per operation, not proven.

**Neutral:**
- The oracle loop is the upstream repo's own code, pasted verbatim (docs/method/pinned_source_excerpts.md); only the fast arithmetic is the second implementation.

## Confirmation
`uv run pytest -q -k oracle`
Pinned by `tests/unit/test_fastmath.py::test_forward_matches_the_oracle_to_float32_noise`. The no-shared-code rule itself has no test. It holds by review.
