# ADR-0009: A locked SM clock and an exclusive GPU as preconditions for timing
Status: accepted

## Context and problem statement
Throughput on a GPU moves with the SM clock and with other processes sharing the card. A speedup measured while the clock floats or another job computes is a property of the moment, not of the trainer. Locking clocks needs root. The rule could be relaxed only if every timing were reported as a ratio taken in the same instant on the same unlocked card, which the paired design does not guarantee.

## Considered options
- **Time on whatever state the card is in and record it** -- no setup; wins if timing noise were smaller than the effects being claimed.
- **Warn on a floating clock or a busy card** -- no refusal; wins if the reader checks the warning every time.
- **Lock the SM clock, verify the lock against the card, refuse a card another process computes on, and reset the clock whatever happens** -- timings are comparable; wins if root is available on the measuring machine.

## Decision
We will lock the SM clock for every stage of a GPU run when a clock value is given on the command line (a run without one is unlocked), check that the card reports the locked value, refuse to measure on a card another process is computing on, and always reset the clock on exit. Addressing is by device UUID so no other card can be touched. A run on a shared workstation, with no root and other processes on the card, names each precondition it waives on the command line (`--no-clock-lock` for the clock, `--waive gpu_exclusive` for the card). The report lists every waived check beside the verdicts, and S7 reports every speedup against the A/A timing floor measured in the same run, so a speedup inside that floor is reported as not resolved. Correctness stages (S2 to S6) do not depend on the clock or the card; only S7 does.

## Consequences
**Positive:**
- Timings are taken at one known clock, so runs on different days are comparable.
- A lock that did not take is an error, not a silently unlocked run.
- The clock is reset on every exit path, including failure.

**Negative:**
- A locked, exclusive certification needs root and an otherwise idle card; on a shared workstation the run is a waived one, and its speed numbers from `cgeval bench` carry the A/A floor as their only noise bound.
- A clock chosen below the card's boost make absolute throughput lower than the card can reach.
- A card that is not idle blocks the run unless the caller names the waiver; the waived run produces a flagged number.

**Neutral:**
- The GPU is sampled after every timed run, but only a per-backend throttled flag (a throttle reason was listed) is kept; clock, power and temperature values are not recorded beside the timings.
- The S0 `clocks_locked` check passes whenever a clock value was given on the command line and fails only for a run without one; a value that does not take is rejected earlier by `ClockGuard`.

## Full and light graphs in the seed-batched trainer
The seed-batched trainer advances many seeds in one captured step, and a metric row is needed only every few steps. Computing every metric on every step wastes the time the trainer exists to save. The trainer therefore captures a full graph (step, evaluation, every metric) and a light graph (step only) over the same static buffers, and replays the full graph on the steps whose row is kept and the light graph on all others. A step is labelled by the number of steps taken after it, as in the other trainers, so kept rows land on the same labels and stages compare them directly. The saving matters only while rows are sparse. If every step kept a row, one graph would be enough. Costs: two graphs share buffers, so an aliasing fault shows only as wrong numbers that later stages must catch; a second graph's memory is paid even when rows are rare; a missing light graph is a silent slowdown, not an error.
## Confirmation
`uv run pytest -q -k "clock or ClockGuard"`; `uv run pytest -q tests/unit/test_vectorized_backend.py` for the graph cadence.
Pinned by `tests/unit/test_env_clocks.py::test_the_guard_locks_on_enter_and_resets_even_when_the_block_raises`. The refusal to measure on a busy card has no named test.
