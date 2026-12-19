"""Short lane-matrix comparison: S3 and S4 over cpu, eager_gpu, cudagraph and vectorized.

Every lane is graded against every other lane (S4 pair check with the derived margins of
docs/theory/margins.md) and against its own arithmetic key (S3). The run is sized so each lane's
stage finishes within a minute: 8 probe seeds (the leakage canary needs more than 7), 10 steps,
check steps 1, 2 and 10. Prints one line per lane and stage with its wall time, then the pair matrix
of err/bound ratios (pass at 1 or less).

Writes ``runs/matrix_<stamp>/report.md`` (green PASS / red FAIL per stage and pair, and against
the 60 s time budget) and ``matrix.json``.

Usage: python utils/run_matrix.py [--steps 10] [--seeds 8] [--runs-dir runs]
Set ALLOW_BUSY_GPU=1 to run beside other processes; pin the 4090 with CUDA_VISIBLE_DEVICES.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from cgeval.adapters.run_store import RunStore
from cgeval.app.api import NANDA_SPEC
from cgeval.app.eval_train import StageEvent, TrainContext
from cgeval.app.record import RunRecord
from cgeval.app.registry import build_backend, build_fp64_reference
from cgeval.app.stages.s3_bit_exact import run_s3
from cgeval.app.stages.s4_one_step import CHECK_STEPS, run_s4
from cgeval.core.env_rules import EnvPin
from cgeval.core.ports import BackendName, TrainerBackend
from cgeval.core.spec import SeedPlan
from cgeval.core.verdicts import StageVerdict, Verdict

__all__ = ["main"]

_LANES: tuple[BackendName, ...] = (
    BackendName.CPU,
    BackendName.EAGER_GPU,
    BackendName.CUDAGRAPH,
    BackendName.VECTORIZED,
)
_BUDGET_S = 60.0  # each lane stage must finish within this (a minute is fine for one run)
_PAIR_PREFIX = "pair_vs_"
_PAIR_SUFFIX = "_err_over_bound"


class _Silent:
    def on_event(self, event: StageEvent) -> None:
        del event


def _context(steps: int, n_seeds: int) -> TrainContext:
    spec = replace(NANDA_SPEC, n_steps=steps, metrics_every_steps=1, flush_every_steps=1)
    seeds = SeedPlan.of(n_seeds)
    backends: dict[BackendName, TrainerBackend] = {
        lane: build_backend(lane, spec, seeds.split, None) for lane in _LANES
    }
    return TrainContext(
        spec=spec,
        seeds=seeds,
        backends=backends,
        record=RunRecord(),
        progress=_Silent(),
        persist=lambda _record: None,
        env_pin=EnvPin(torch_version="", driver_major_min=0),
        clocks_locked=False,
        step_reference=build_fp64_reference(spec, seeds.split),
    )


def _lane_name(verdict: StageVerdict) -> str:
    return "-" if verdict.backend is None else verdict.backend.value


def _pair_ratios(verdicts: list[StageVerdict]) -> dict[tuple[str, str], float]:
    ratios: dict[tuple[str, str], float] = {}
    for v in verdicts:
        for key, value in v.measured.items():
            if key.startswith(_PAIR_PREFIX):
                other = key.removeprefix(_PAIR_PREFIX).removesuffix(_PAIR_SUFFIX)
                ratios[(_lane_name(v), other)] = value
    return ratios


def _mark(ok: bool) -> str:
    return "🟢 PASS" if ok else "🔴 FAIL"


def _report(
    verdicts: list[StageVerdict], ratios: dict[tuple[str, str], float], steps: int, seeds: int
) -> str:
    """The matrix as a Markdown report: green for PASS, red for FAIL, per row and per cell."""
    lines: list[str] = [
        "# Lane matrix report (S3 + S4)",
        "",
        f"{steps}-step run, {seeds} probe seeds; S4 graded at steps "
        f"{', '.join(str(s) for s in CHECK_STEPS if s <= steps)}. Limits: S3 max ULP 0; S4 err/bound <= 1.0 "
        "(derived margins, `docs/theory/margins.md`); each lane stage <= "
        f"{_BUDGET_S:.0f} s.",
        "",
        "## Stages",
        "",
        "| Stage | Lane | Verdict | Time | Within budget | Detail |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for v in verdicts:
        fast = v.duration_s <= _BUDGET_S
        lines.append(
            f"| {v.stage.name} | {_lane_name(v)} | {_mark(v.verdict is Verdict.PASS)} | "
            f"{v.duration_s:.1f} s | {'🟢 yes' if fast else '🔴 no'} | {v.reason[:140]} |"
        )
    lines += [
        "",
        "## S4 pair matrix, err/bound (row lane vs column lane)",
        "",
        "| | " + " | ".join(lane.value for lane in _LANES) + " |",
        "| --- |" + " --- |" * len(_LANES),
    ]
    for row in _LANES:
        cells: list[str] = []
        for col in _LANES:
            r = ratios.get((row.value, col.value))
            cells.append("-" if r is None else f"{'🟢' if r <= 1.0 else '🔴'} {r:.3g}")
        lines.append(f"| {row.value} | " + " | ".join(cells) + " |")
    overall = all(v.verdict is Verdict.PASS for v in verdicts) and all(
        r <= 1.0 for r in ratios.values()
    )
    return "\n".join([*lines, "", f"**Overall: {_mark(overall)}**", ""])


def _write_run(report: str, verdicts: list[StageVerdict], runs_dir: Path) -> Path:
    """Save ``report.md`` and ``matrix.json`` in ``runs/matrix_<stamp>/``; return the directory."""
    run_dir = runs_dir / f"matrix_{datetime.now().strftime('%Y%m%dT%H%M%S')}"
    run_dir.mkdir(parents=True)
    store = RunStore(run_dir)
    store.write_text("report.md", report)
    rows = [
        {
            "stage": v.stage.name,
            "lane": _lane_name(v),
            "verdict": v.verdict.value,
            "duration_s": v.duration_s,
            "measured": dict(v.measured),
            "thresholds": dict(v.thresholds),
            "reason": v.reason,
        }
        for v in verdicts
    ]
    store.write_text("matrix.json", json.dumps(rows, indent=2))
    return run_dir


def main(argv: Sequence[str] | None = None) -> int:
    """Run S3 and S4 for every lane, write the report; return 1 when any verdict fails."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument(
        "--steps", type=int, default=10, help="training steps per trainer (default 10)"
    )
    parser.add_argument("--seeds", type=int, default=8, help="probe seeds per trainer (default 8)")
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="where the matrix_* run folder goes (default runs/)",
    )
    args = parser.parse_args(argv)
    ctx = _context(int(args.steps), int(args.seeds))
    verdicts: list[StageVerdict] = []
    for lane in _LANES:
        for stage_fn in (run_s3, run_s4):
            (verdict,) = stage_fn(ctx, (lane,))
            verdicts.append(verdict)
            print(
                f"{verdict.stage.name:<18} {lane.value:<11} {verdict.verdict.value:<5} "
                f"{verdict.duration_s:6.1f}s  {verdict.reason[:110]}"
            )
    ratios = _pair_ratios(verdicts)
    report = _report(verdicts, ratios, int(args.steps), int(args.seeds))
    print(f"\nreport: {_write_run(report, verdicts, args.runs_dir)}/report.md")
    print("\nS4 pair matrix, err/bound (row lane vs column lane):")
    print(f"{'':<11}" + "".join(f"{lane.value:>12}" for lane in _LANES))
    for row in _LANES:
        cells = (ratios.get((row.value, col.value)) for col in _LANES)
        print(
            f"{row.value:<11}" + "".join(f"{'-' if c is None else f'{c:.3g}':>12}" for c in cells)
        )
    return int(any(v.verdict is not Verdict.PASS for v in verdicts))


if __name__ == "__main__":
    raise SystemExit(main())
