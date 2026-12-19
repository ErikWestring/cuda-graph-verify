"""``cgeval bench``: time one trainer against an eager baseline and print a one-line verdict.

Alone this is a speed guide, not a certificate: it runs no parity stage. With ``--certified`` it
quotes a speedup only when that certify run is green for both trainers. The timing rounds are the
interleaved rounds of ``run_rounds``. A trainer is a
registered name or ``module:Class``; the class is registered under its snake-case name.
"""

import contextlib
import importlib
import io
import re
import sys
from collections.abc import Generator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from cgeval.adapters.clocks import GpuSampler
from cgeval.app.api import NANDA_SPEC
from cgeval.app.bench import RoundPlan, run_rounds
from cgeval.app.certificate import certified_digest, require_certified
from cgeval.app.registry import BACKENDS, backend_sources, build_backend, register_backend
from cgeval.core.errors import UsageError
from cgeval.core.ports import BackendName
from cgeval.core.spec import SeedPlan

__all__ = [
    "NOISY_AA_RATIO",
    "BenchReport",
    "BenchRow",
    "BenchSettings",
    "break_even_seed_steps",
    "format_report",
    "resolve_trainer",
    "run_bench",
]

# An A/A arm (the baseline timed twice) whose slowest round is over this many times its fastest
# says the machine is too noisy to read a speedup from.
NOISY_AA_RATIO = 1.25


MIN_ROUNDS = 2


@dataclass(frozen=True)
class BenchSettings:
    """What to time: the trainer, its baseline (None = eager for this machine) and the load."""

    trainer: str
    baseline: str | None
    n_seeds: int
    n_rounds: int
    n_steps: int
    certified: Path | None = None  # a certify results.json; set, the speedup needs it green
    certified_config: Path | None = None  # that certify run's --config, when it had one

    def __post_init__(self) -> None:
        """Reject a config without a certificate, or a run too short to measure noise."""
        if self.certified_config is not None and self.certified is None:
            raise UsageError("--certified-config needs --certified")
        if self.n_rounds < MIN_ROUNDS:
            raise UsageError(f"--rounds must be at least {MIN_ROUNDS}: noise needs two rounds")


@dataclass(frozen=True)
class BenchRow:
    """One trainer's median times: the whole run and the stepping alone (capture left out)."""

    name: BackendName
    end_to_end_s: float
    stepping_s: float
    stepping_range_s: tuple[float, float]  # fastest and slowest round


@dataclass(frozen=True)
class BenchReport:
    """The timed trainer, its baseline, the work done and the A/A noise."""

    trainer: BenchRow
    baseline: BenchRow
    work_seed_steps: int
    aa_ratio: float
    trainer_ref: str  # as typed: the only form certify can resolve for a user's class
    n_steps: int  # training steps per run, each stepping every seed
    n_rounds: int  # timed runs of each arm; the rows are their medians
    certified: Path | None = None
    throttled: frozenset[BackendName] = frozenset()  # lanes that ran on a throttled card

    @property
    def is_noisy(self) -> bool:
        """True when the A/A arm is too spread out to read a speedup from."""
        return self.aa_ratio > NOISY_AA_RATIO


def _snake(class_name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", class_name).lower()


def resolve_trainer(ref: str) -> BackendName:
    """Turn a registered name or ``module:Class`` into a registered backend name.

    Raises ``UsageError`` naming the fix when the module or class cannot be found.
    """
    if ":" not in ref:
        return BackendName(ref)
    module_name, _, class_name = ref.partition(":")
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)  # a console script does not put the folder it runs in on the path
    try:
        factory = getattr(importlib.import_module(module_name), class_name)
    except ImportError as err:
        raise UsageError(
            f"cannot import {module_name!r} ({err}); run from the folder that holds it"
        ) from err
    except AttributeError as err:
        raise UsageError(f"module {module_name!r} has no class {class_name!r}") from err
    name = BackendName(_snake(class_name))
    _ = backend_sources()  # an installed entry point of the same class must be found first
    if BACKENDS.get(name) is factory:
        return name
    return register_backend(name.value, factory, source=f"bench {ref}")


def _default_baseline() -> str:
    return "eager_gpu" if torch.cuda.is_available() else "cpu"


@contextlib.contextmanager
def _clock_probe() -> Generator[GpuSampler | None]:
    """The card's throttle probe for the timed rounds; None on a machine with no CUDA GPU."""
    if not torch.cuda.is_available():
        yield None
        return
    sampler = GpuSampler()
    try:
        yield sampler
    finally:
        sampler.close()


def _own_baseline_message(name: BackendName, is_default_baseline: bool) -> str:
    if is_default_baseline:
        return (
            f"{name.value!r} is the default baseline on this machine (no CUDA GPU), so it cannot be"
            " benched against itself; bench a different trainer, or pass --baseline for another one"
        )
    return (
        f"{name.value!r} was also passed as --baseline; a trainer timed against itself says nothing"
    )


def _spread(series: np.ndarray) -> float:
    """Slowest over fastest round of one arm."""
    return float(series.max() / series.min())


def break_even_seed_steps(report: BenchReport) -> float | None:
    """Seed-steps after which the trainer's capture cost is repaid, or None if it is no faster."""
    t, b = report.trainer, report.baseline
    saved_per_seed_step = (b.stepping_s - t.stepping_s) / report.work_seed_steps
    if saved_per_seed_step <= 0:
        return None
    capture_s = max(t.end_to_end_s - t.stepping_s, 0.0)
    return capture_s / saved_per_seed_step


def run_bench(settings: BenchSettings) -> BenchReport:
    """Time the trainer and its baseline over interleaved rounds and return the medians."""
    name = resolve_trainer(settings.trainer)
    baseline = BackendName(settings.baseline or _default_baseline())
    if name == baseline:
        raise UsageError(_own_baseline_message(name, settings.baseline is None))
    if settings.certified is not None:  # refuse before any GPU time is spent
        digest = certified_digest(settings.certified_config, NANDA_SPEC)
        require_certified(settings.certified, (name, baseline), digest)
    # One metric row and one flush at the end: the timing is the stepping, not the logging.
    spec = replace(
        NANDA_SPEC,
        n_steps=settings.n_steps,
        metrics_every_steps=settings.n_steps,
        flush_every_steps=settings.n_steps,
    )
    seed_plan = SeedPlan()
    seeds = tuple(range(1000, 1000 + settings.n_seeds))
    plan = RoundPlan(seeds, settings.n_rounds, seed_plan.perf_order)
    held = io.StringIO()  # torch's chatter ("Moving model to device"), shown only on failure
    try:
        with contextlib.redirect_stdout(held), contextlib.redirect_stderr(held):
            backends = {n: build_backend(n, spec, seed_plan.split) for n in (baseline, name)}
            with _clock_probe() as clocks:
                rounds = run_rounds(backends, [name, baseline], baseline, plan, clocks)
    except Exception:
        sys.stderr.write(held.getvalue())
        raise

    def row(n: BackendName) -> BenchRow:
        return BenchRow(
            n,
            float(np.median(rounds.end_to_end[n])),
            float(np.median(rounds.timed[n])),
            (float(rounds.timed[n].min()), float(rounds.timed[n].max())),
        )

    return BenchReport(
        row(name),
        row(baseline),
        len(seeds) * spec.n_steps,
        float(max(rounds.aa.max() / rounds.aa.min(), _spread(rounds.aa_end_to_end))),
        settings.trainer,
        spec.n_steps,
        settings.n_rounds,
        settings.certified,
        rounds.throttled,
    )


def _method_line(report: BenchReport) -> str:
    """Sample size, interval and method of the table above (FR-27)."""
    ranges = ", ".join(
        f"{r.name.value} {r.stepping_range_s[0]:.3g}-{r.stepping_range_s[1]:.3g} s"
        for r in (report.trainer, report.baseline)
    )
    return (
        f"medians of {report.n_rounds} interleaved rounds after warm-up, "
        f"{report.work_seed_steps} seed-steps each; stepping min-max: {ranges}"
    )


def _closing_line(report: BenchReport) -> str:
    if report.certified is not None:
        return f"Certified: S1-S4 green for both trainers in {report.certified}"
    certify = f"cgeval certify --cpu|--gpu --trainer {report.trainer_ref}"
    return f"A speed guide, not a certificate. To certify: {certify}"


def format_report(report: BenchReport) -> str:
    """The verdict line, then a table of rates; a noisy A/A arm replaces the verdict."""
    if report.throttled:
        lanes = ", ".join(sorted(n.value for n in report.throttled))
        return (
            f"THROTTLED: the card throttled while timing {lanes}, so no speed number is quoted;"
            f" let it cool and rerun\n\n{_closing_line(report)}"
        )
    t, b = report.trainer, report.baseline
    if report.is_noisy:
        verdict = (
            f"NOISY: the baseline varies {report.aa_ratio:.2f}x against itself "
            f"(limit {NOISY_AA_RATIO:.2f}x); rerun on an idle GPU"
        )
    else:
        verdict = (
            f"{t.name.value}: {b.end_to_end_s / t.end_to_end_s:.2f}x {b.name.value} end to end, "
            f"{b.stepping_s / t.stepping_s:.2f}x stepping only, noise {report.aa_ratio:.2f} (OK)"
        )
    work = report.work_seed_steps
    lines = [
        verdict,
        "",
        f"{'trainer':20s} {'end to end':>12s} {'stepping only':>14s}  (seed-steps/s)"
        f" {'step time':>11s}",
    ]
    for r in (t, b):
        lines.append(
            f"{r.name.value:20s} {work / r.end_to_end_s:12.0f} {work / r.stepping_s:14.0f}"
            f"{'':17s} {1000 * r.stepping_s / report.n_steps:8.3f} ms"
        )
    lines += ["", _method_line(report)]
    n_star = break_even_seed_steps(report)
    if n_star is not None and n_star >= 1:  # below one seed-step there is nothing to repay
        lines += ["", f"capture and setup are repaid after {n_star:,.0f} seed-steps"]
    lines += ["", _closing_line(report)]
    return "\n".join(lines)
