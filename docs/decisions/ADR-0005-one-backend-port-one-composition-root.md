# ADR-0005: Ports and adapters, with one backend port and one composition root
Status: accepted

## Context and problem statement
Every stage grades some trainer against another, and the trainers differ widely: CPU eager, GPU eager, several graph variants, and a seed-batched trainer. A stage that names a concrete trainer cannot be tested without a GPU and cannot be reused for a new trainer. Stages must work from a trainer name alone, and a trainer the build cannot run must be refused, not replaced by a similar one. A user's trainer should conform by shape and inherit nothing from the harness.

## Considered options
- **Stages construct the trainer they need** -- fewest layers; wins if there were one trainer and one device.
- **A plugin registry that trainers register into at import** -- open to new trainers without edits; wins if third parties added trainers.
- **One port plus one table in one module that is the only place naming concrete trainers** -- stages stay device-free; wins if refusals must be loud and the table is the one place to look.
- **That table, open to a user's trainer through an entry-point group** -- the table stays the single place stages ask, and a user's package adds a row without editing this repo; wins if people bring their own trainers.

## Decision
The harness is hexagonal: the core owns the ports, trainers are adapters, and imports point inward (core ← adapters ← app ← cli). Two ports face outward: `TrainerBackend` (the spec given once at construction, then `capabilities`, `train` and `step_from`) and `MetricSink` (where metric windows go); smaller Protocols sit at app seams (`ProgressSink`, `StepReference`). `TrainerBackend` is a structural Protocol, so no adapter, built-in or user, subclasses a harness base class; the typed table `BackendFactory -> TrainerBackend` is where the type checker verifies them.

We will have stages depend only on that port and a trainer name, and keep a single registry module that maps trainer names to concrete trainers and builds them. No stage, bench or CLI module imports a concrete trainer (enforced by import-linter); the registry builds them, and the canary and probe modules in app also subclass them to plant faults. A trainer name is any lowercase identifier, not a closed enum; the built-in trainers fill the table, and a user adds one with `register_backend`, the `cgeval.backends` entry-point group, or by passing `module:Class` to `--trainer`. A trainer without an entry raises `UnknownBackendError` listing the available ones; a duplicate name raises `DuplicateBackendError` saying who registered it.

Six import-linter contracts hold this shape, checked by the gate: (1) the layers, exhaustive, so a new top-level module must be placed; (2) core imports no subprocess, threading, socket, GPU-driver, CLI or plotting modules; (3) the eager, cudagraph and vectorized adapters are independent of each other; (4) stages are independent and share state only through `RunRecord`, a typed artefact store whose reads name the expected model class; (5) stages, bench and CLI never import a backend directly; (6) adapters and the registry never import the planted bugs, so a production adapter cannot plant one.

## Consequences
**Positive:**
- Stage logic is testable with a fake trainer on machine without a GPU.
- Adding a trainer means one adapter and one registration, not an edit of this repo and not any stage.
- A trainer that is not built here fails loudly and names the alternatives.
- The port ships with an executable contract: subclass `cgeval.testing.BackendContract`, set `factory`, and get one pytest test per requirement R1-R9 in your own CI (or run `cgeval check-backend`). It runs on a tiny CPU model; a fault that is deterministic and inside the numeric limits passes it.
- Stages are independent, and each lane's next stage is decided by one pure function, `lane_rule`, from the trainer's `Role`.
- Illegal comparisons are hard to express: `Stage`, `Verdict`, `Role` and `Device` are closed enums, port values are frozen dataclasses, `BackendName` validates its form, and `BitwisePair.of` refuses two runs of different arithmetic, spec, seeds or step grid before comparing them bit for bit.
- The trainers' arithmetic is a verbatim, hash-pinned excerpt of the original trainer code ([pinned source excerpts](../method/pinned_source_excerpts.md)), so an edit to it fails the tests.

**Negative:**
- The composition module imports every adapter, so it is the one place where a heavy import can surface.
- A user's trainer runs inside the harness process, so a faulty one can crash a run; the contract checks of the backend kit are what catch it before a certification.
- Only the eager trainers offer checkpointing; the others refuse it. The caller has to know that rule.

**Neutral:**
- The fp64 reference is built through the same module but is not one of the trainers.
- The canary and probe modules in app subclass concrete adapters (`s4_probe`, `gpu_canary`, `vec_canary_backend`); contract (5) forbids only direct imports from stages, bench and CLI, so it allows them.

## One directory per run, written by atomic rename
A run produces a results file, a report and, when measured, an environment record. Every file is written to a temporary name in the run directory and renamed into place; the temporary file is removed if the write fails. So a reader never sees a half-written results file, and a failed write leaves no stray file. Runs are plain files that can be read without the harness. Limits: rename is atomic per file, not per run, so a new results file can sit next to an old report; the directory is not locked, so two runs given one directory overwrite each other; the write is not synced, so a power loss can leave an empty file. Test: `uv run pytest -q tests -k "run_store"`.

## Frozen validated models at every boundary
The results record is read back by tools the harness does not control: the report renderer, the publish checks and a reader's own script. Every record is a pydantic model with `frozen=True` and `extra="forbid"`, rooted at `ResultsV2` for `results.json`, and validates ranges on construction (finiteness for verdicts, interval order, sample size at least one), so writer and reader share one definition of a valid record. A committed schema file is compared with the model's schema so the two cannot drift. Adding a field means regenerating the schema; older records with different keys are rejected; infinity is carried as a string where a ratio can be infinite. Test: `uv run pytest -q tests/unit/test_boundary_models.py`.

## Confirmation
`uv run lint-imports && uv run pytest -q tests/unit -k "registry or build_backend"`
Pinned by the import-linter contract "Only the registry knows concrete backends" (`pyproject.toml`) and `tests/unit/test_registry.py::test_an_unbuilt_lane_is_refused_with_the_available_list`.
