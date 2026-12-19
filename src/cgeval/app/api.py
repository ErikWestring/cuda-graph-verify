"""The library entry points: run the eval train, write the run's files, return its results.

``evaluate`` is the one call for a library user: the CPU certification of a run config (the Nanda
spec when none is given), with no subprocess and no GPU. A red lane is a verdict in the returned
``ResultsV2``, never an exception; a config whose values clash raises ``ConfigError`` (a
``UsageError``) before any stage runs. ``certify_cpu`` and ``certify_gpu`` are what the command
line calls.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch

from cgeval.adapters._src_gpu_preflight import assert_gpu_clean, torch_index_for
from cgeval.adapters.clocks import ClockGuard, GpuSampler
from cgeval.adapters.config import ConfigV1
from cgeval.adapters.env import live_gpu_uuid, pin_determinism
from cgeval.adapters.report_render import render_markdown
from cgeval.adapters.run_store import RunStore
from cgeval.app.eval_train import EvalTrain, ProgressSink, StageEvent, StageFn, TrainContext
from cgeval.app.full_run import FullRunComparison, compare_full_run
from cgeval.app.record import ArtefactKey, RunRecord
from cgeval.app.registry import build_backend, build_fp64_reference, implemented_backends
from cgeval.app.reuse import PriorRun, load_prior, restore_artefacts
from cgeval.app.selection import Selection, select_lanes, select_stages
from cgeval.app.stages.s0_preflight import run_s0
from cgeval.app.stages.s1_calibrate import run_s1
from cgeval.app.stages.s2_per_op import run_s2
from cgeval.app.stages.s3_bit_exact import run_s3
from cgeval.app.stages.s4_one_step import run_s4
from cgeval.app.stages.s8_report import run_s8
from cgeval.core.arithmetic import Device
from cgeval.core.env_rules import EnvPin, PreflightCheck
from cgeval.core.errors import UsageError
from cgeval.core.perf import ClockProbe
from cgeval.core.ports import BackendName, CheckpointPolicy
from cgeval.core.results_schema import ResultsV2
from cgeval.core.spec import ModelSpec, OptimSpec, RunSpec, SeedPlan
from cgeval.core.verdicts import Stage

__all__ = [
    "NANDA_SPEC",
    "GpuOptions",
    "certify_cpu",
    "certify_gpu",
    "check_devices",
    "compare_full_runs",
    "evaluate",
]

NANDA_SPEC = RunSpec(
    model=ModelSpec(p=113, d_model=128, n_heads=4, d_mlp=512),
    optim=OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0),
    train_fraction=0.3,
    n_steps=50_000,
    metrics_every_steps=100,
    flush_every_steps=1000,
)
_CPU_STAGES: tuple[tuple[Stage, StageFn], ...] = (
    (Stage.S1_AA_CALIBRATE, run_s1),
    (Stage.S2_PER_OP, run_s2),
    (Stage.S3_BIT_EXACT, run_s3),
    (Stage.S4_ONE_STEP_FP64, run_s4),
    (Stage.S8_REPORT, run_s8),
)
# The certify path is S0 to S4 plus the report: lane against lane, nothing else.
_GPU_STAGES: tuple[tuple[Stage, StageFn], ...] = (
    (Stage.S0_PREFLIGHT, run_s0),
    *_CPU_STAGES,
)
_GPU_NAME = "4090"  # GPU work runs on the 4090 only


def _gpu_index() -> int:
    """Torch index of the 4090, or a UsageError that names what was expected and what was found."""
    try:
        return torch_index_for(_GPU_NAME)
    except RuntimeError as err:
        found = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        raise UsageError(
            f"certify --gpu needs an RTX {_GPU_NAME}; found {found or 'no CUDA device'}"
            " (check CUDA_VISIBLE_DEVICES). Use `certify --cpu` on a machine without it."
        ) from err


_GPU_PIN = EnvPin(torch_version="2.15.0+cu132", driver_major_min=570)
_CPU_PIN = EnvPin(torch_version="", driver_major_min=0)
_BOTH = frozenset({Device.CPU, Device.CUDA})


class _Silent:
    """The default progress sink of a library call: no output."""

    def on_event(self, event: StageEvent) -> None:
        del event


@dataclass(frozen=True)
class _Plan:
    lanes: Sequence[BackendName]
    stages: tuple[tuple[Stage, StageFn], ...]
    pin: EnvPin
    clocks_locked: bool
    progress: ProgressSink
    devices: frozenset[Device]  # the devices a lane may run on in this mode
    checkpoint: CheckpointPolicy | None = None
    clocks: ClockProbe | None = None
    prior: PriorRun | None = None


def check_devices(ctx: TrainContext, allowed: frozenset[Device]) -> None:
    """A lane on a device this mode cannot reach is a usage error naming the mode to use."""
    for name, backend in ctx.backends.items():
        device = backend.capabilities().arithmetic.device
        if device not in allowed:
            raise UsageError(f"trainer {name.value!r} runs on {device.value}; use certify --gpu")


def _certify(out_dir: Path, spec: RunSpec, plan: _Plan) -> ResultsV2:
    seeds = SeedPlan.of(spec.n_seeds)
    store = RunStore(out_dir)

    def persist(record: RunRecord) -> None:
        """Called after every stage: a crash later still leaves the verdicts so far on disk."""
        store.write_verdicts(record.verdicts)

    ctx = TrainContext(
        spec=spec,
        seeds=seeds,
        backends={
            # Only the CPU lane is long enough to need a checkpoint; the GPU lanes rerun in minutes.
            name: build_backend(
                name, spec, seeds.split, plan.checkpoint if name is BackendName.CPU else None
            )
            for name in plan.lanes
        },
        record=RunRecord(),
        progress=plan.progress,
        persist=persist,
        env_pin=plan.pin,
        clocks_locked=plan.clocks_locked,
        step_reference=build_fp64_reference(spec, seeds.split),
        clocks=plan.clocks,
    )
    check_devices(ctx, plan.devices)
    reused = {} if plan.prior is None else plan.prior.verdicts
    if plan.prior is not None:
        devices = {n: b.capabilities().arithmetic.device.value for n, b in ctx.backends.items()}
        restore_artefacts(plan.prior, ctx.record, devices)
    record = EvalTrain(plan.stages, ctx, reused).run()
    results = record.get(ArtefactKey.RESULTS, ResultsV2)
    persist(record)
    store.write_results(results, render_markdown(results))
    return results


def certify_cpu(
    out_dir: Path,
    spec: RunSpec = NANDA_SPEC,
    checkpoint: CheckpointPolicy | None = None,
    progress: ProgressSink | None = None,
    selection: Selection | None = None,
) -> ResultsV2:
    """Run the CPU stages and write ``results.json`` and ``report.md`` under ``out_dir``.

    With a ``checkpoint`` policy a killed run resumes each seed from its last checkpoint. A
    ``selection`` keeps only the named stages and adds the named lanes (CPU-device ones) to the
    CPU reference.
    """
    sink = _Silent() if progress is None else progress
    wanted = Selection() if selection is None else selection
    lanes = select_lanes((BackendName.CPU,), wanted.lanes, (BackendName.CPU,))
    stages = select_stages(_CPU_STAGES, wanted.stages)
    plan = _Plan(lanes, stages, _CPU_PIN, False, sink, frozenset({Device.CPU}), checkpoint)
    return _certify(out_dir, spec, plan)


@dataclass(frozen=True)
class GpuOptions:
    """The optional knobs of a GPU run."""

    progress: ProgressSink | None = None
    waived: frozenset[PreflightCheck] = frozenset()
    checkpoint: CheckpointPolicy | None = None
    reuse_results: Path | None = None  # a prior results.json: its passed stages are not rerun
    selection: Selection = field(default_factory=Selection)


def certify_gpu(
    out_dir: Path,
    sm_mhz: int | None,
    spec: RunSpec = NANDA_SPEC,
    options: GpuOptions | None = None,
) -> ResultsV2:
    """Run S0 to S4 and the report on the 4090; ``sm_mhz`` locks the SM clock (needs root).

    With a ``checkpoint`` policy the CPU lane saves each seed on the policy's timer and resumes.

    Raises ``GPUBusyError`` when another process computes on the 4090, unless ``waived`` holds
    GPU_EXCLUSIVE. Every waived S0 condition is named in the S0 reason, so the report shows it.
    """
    opts = GpuOptions() if options is None else options
    waived, checkpoint = opts.waived, opts.checkpoint
    device = _gpu_index()
    # Bare "cuda" tensors, the env probe and the sampler all follow torch's current device.
    torch.cuda.set_device(device)
    if PreflightCheck.GPU_EXCLUSIVE not in waived:
        assert_gpu_clean(device)
    pin_determinism()
    lanes = select_lanes(
        implemented_backends(), opts.selection.lanes, (BackendName.CPU, BackendName.EAGER_GPU)
    )
    stages = select_stages(_GPU_STAGES, opts.selection.stages)
    sampler = GpuSampler(device)
    sink = _Silent() if opts.progress is None else opts.progress
    try:
        locked = sm_mhz is not None
        pin = replace(_GPU_PIN, waived=waived)
        prior = None if opts.reuse_results is None else load_prior(opts.reuse_results)
        plan = _Plan(lanes, stages, pin, locked, sink, _BOTH, checkpoint, sampler, prior)
        if sm_mhz is None:
            return _certify(out_dir, spec, plan)
        with ClockGuard(live_gpu_uuid(device), sm_mhz):
            return _certify(out_dir, spec, plan)
    finally:
        sampler.close()


def compare_full_runs(
    out_dir: Path, spec: RunSpec = NANDA_SPEC, trainers: Sequence[BackendName] = ()
) -> list[FullRunComparison]:
    """Train each CUDA trainer beside eager GPU over the whole run and write ``full_run.md``.

    For a person to judge; it certifies nothing. ``trainers`` empty means every CUDA trainer.
    """
    torch.cuda.set_device(_gpu_index())
    pin_determinism()
    seeds = SeedPlan.of(spec.n_seeds)
    names = select_lanes(implemented_backends(), tuple(trainers), (BackendName.EAGER_GPU,))
    built = {n: build_backend(n, spec, seeds.split, None) for n in names}
    baseline = built.pop(BackendName.EAGER_GPU)
    rows = [
        compare_full_run(trainer, baseline, seeds.training, spec.metrics_every_steps)
        for trainer in built.values()
        if trainer.capabilities().arithmetic.device is Device.CUDA
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    body = "".join(f"- **{r.trainer.value}**: {r.summary}\n" for r in rows)
    _ = (out_dir / "full_run.md").write_text(f"# Full-run comparison\n\n{body}", encoding="utf-8")
    return rows


def evaluate(out_dir: Path, config: ConfigV1 | None = None) -> ResultsV2:
    """CPU-certify ``config`` (the Nanda spec when None) and write its files under ``out_dir``."""
    spec = NANDA_SPEC if config is None else config.to_spec()
    return certify_cpu(out_dir, spec)
