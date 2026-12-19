# ADR-0007: A speedup number cannot exist next to a red stage
Status: accepted

## Context and problem statement
A speedup is the number people quote on its own. If the harness only warns when a trainer failed an earlier stage, a report can still hold the number and a reader will use it. The rule that a failed trainer has no speedup must hold for every code path that builds a row, including future ones. It can be relaxed only if a speedup were never published outside the results record.

## Considered options
- **Check at report time and print a warning** -- cheap; wins if every consumer reads the warning.
- **Filter red trainers out of the speedup table** -- hides the row; wins if a missing row were as informative as a withheld one.
- **Make the invalid row unconstructible: a timed row requires the stage verdicts that certify it, and any other status carries no number** -- the rule holds everywhere; wins if the record is built through one validated type.

## Decision
Revised: the timing stage S7 and its row type were removed, and `cgeval bench` is the only speed measurement. With `--certified`, `bench` reads a certify run's verdicts and refuses to quote a number for a trainer with a red or missing stage, naming that stage. Without `--certified` it prints a speed guide that claims no certification.

## Consequences
**Positive:**
- A certified number cannot be printed beside a red verdict, and the refusal happens before any GPU time is spent.
- A reader sees why a trainer has no number instead of a silent gap.

**Negative:**
- A harness bug that mislabels a stage as red withholds a valid number, and the cure is a fix, not an override.
- A `bench` run without `--certified` can print a number for a broken trainer.

**Neutral:**
- A certify run's results hold no speed numbers.

## One gate per commit and a separate publish gate
Strangers will read this repository, so two kinds of check protect it. A gate script runs on every commit: lint, format, a ban on suppression comments, types, a static security scan, import-layer contracts and the CPU tests with a coverage floor. A separate publish check scans the working tree and the full git history in named groups (secrets, private paths, doc references, licences, results files), printing each hit as file, line and rule id; an allow-list records every accepted exception. The language-model editorial review is advisory and write its report outside the repository. Visibility of the repository is changed only by its owner, never by a script. Limits: the gate runs GPU tests too on a host with a card, because they are guarded by a CUDA check rather than a marker; the coverage floor is moved by hand; the confirmation below runs the per-commit gate only.

## Confirmation
`uv run pytest -q tests/unit/test_certificate.py`; `bash check.sh` for the per-commit gate.
