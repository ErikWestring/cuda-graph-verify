# ADR-0012: Planted-bug canaries as the proof that the checks bite
Status: accepted

## Context and problem statement
A stage that never fails looks identical to a stage that cannot fail. Hunting for real bugs to test the checks is slow, and the hunt cannot be repeated. The harness needs a fixed, repeatable way to show which stage catches which class of fault, and to say plainly which faults it cannot plant. The canaries would be unnecessary if the checks were proven by an external suite of known-bad trainers.

## Considered options
- **Trust the checks because their unit tests pass** -- no extra machinery; wins if unit tests exercised real faults.
- **Search for naturally occurring bugs** -- realistic; wins if bugs appeared on a schedule.
- **Define a fixed list of faults, each with the stage that must catch it, and inject them from outside the trainers** -- repeatable and countable; wins if the faults can be injected without changing the code under test.

## Decision
We will keep a fixed list of arithmetic and runtime faults, injected by the canary command through a wrapper around a trainer and the operation harness, and a kill matrix that reports each as killed, survived, or not run. Here "killed" means the fault's own check was met (S1 returns FAIL, an op effect of at least `MarginPolicy.min_bug_ratio` = 10 times the margin; `_s1_noise`, `_s2_bugs` and `run_canary`); the catalogue records the stage that should be the first red, but the runner runs no stages and does not compare it. No trainer in a real run accepts a fault, and an import rule keeps the trainers and the trainer table from importing the fault list.

## Consequences
**Positive:**
- The claim "the checks bite" is a count that can be re-run, not an opinion.
- A fault whose own check is not met survives and fails the canary command.
- A fault the build cannot plant is reported as not run, never as caught.

**Negative:**
- The authors choose the faults, so a class of fault nobody thought of have no canary.
- Several faults need a GPU trainer and stay not run on a CPU-only build.
- Some faults have no expected stage, so they cannot be counted as killed.

**Neutral:**
- The fault-plan type in the core module is accepted by no trainer; the canaries use the wrapper instead.

## Confirmation
`uv run pytest -q -k "kill_matrix or canary"`; `cgeval demo-canary` writes its matrix and README by default, so run it with temporary output paths.
Pinned by `tests/unit/test_kill_matrix.py::test_every_runnable_bug_is_killed_at_its_expected_stage` and `tests/unit/test_cli_smoke.py::test_a_surviving_fault_makes_demo_canary_exit_1`.
