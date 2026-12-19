"""The ``cgeval`` command line: certify, demo-canary, backends, bench, check-backend, full-run.

``certify --cpu`` runs S1 to S4 and the report on the CPU reference at the Nanda spec, with no
GPU: the one-command smoke check. ``certify --gpu`` runs every lane through S0 to S4 and
the report on the 4090. Exit code 0 means no lane has a FAIL verdict. The runs themselves are the
library calls of ``cgeval.app.api``; this module parses and prints.
"""

import argparse
import contextlib
import io
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import torch

from cgeval.adapters._src_gpu_preflight import GPUBusyError
from cgeval.adapters.config import load_config
from cgeval.adapters.terminal_render import make_console, render_live_line, render_summary
from cgeval.app.api import (
    NANDA_SPEC,
    GpuOptions,
    certify_cpu,
    certify_gpu,
    compare_full_runs,
)
from cgeval.app.canary import CANARY_SPEC, CanaryStatus, run_all_canaries
from cgeval.app.eval_train import StageEvent
from cgeval.app.kill_matrix import write_kill_matrix
from cgeval.app.registry import backend_sources
from cgeval.app.selection import Selection, parse_stages
from cgeval.app.trainer_bench import BenchSettings, format_report, resolve_trainer, run_bench
from cgeval.check_backend import format_json, format_lines, run_check
from cgeval.cli.gpu_guard import CUDA_MISSING_TEXT, require_gpu
from cgeval.contract import Outcome
from cgeval.core.arithmetic import Device
from cgeval.core.env_rules import PreflightCheck
from cgeval.core.errors import CgevalError, UsageError
from cgeval.core.ports import CheckpointPolicy
from cgeval.core.verdict_view import Light

__all__ = ["app"]

_USAGE_EXIT = 2  # argparse's exit status for bad usage; a UsageError gets the same
_ERROR_EXIT = 1  # any other CgevalError: one line on stderr, the traceback only with --verbose

_CERTIFY_EXAMPLES = """examples:
  cgeval certify --cpu --out runs/cpu-smoke
  cgeval certify --gpu --sm-mhz 2520 --out runs/gpu"""

_DEMO_EXAMPLES = """examples:
  cgeval demo-canary --out runs/demo-canary
  cgeval demo-canary --out results --readme README.md   # refresh the committed table"""


def _emit(line: str) -> None:
    """Write one result line to stdout, the CLI's output channel."""
    sys.stdout.write(line + "\n")


class _PrintSink:
    def __init__(self) -> None:
        self._console = make_console()

    def on_event(self, event: StageEvent) -> None:
        who = "-" if event.backend is None else event.backend.value
        render_live_line(self._console, event.stage.name, who, event.verdict, event.compared)


_CANARY_LIGHT = {
    CanaryStatus.KILLED: Light.GREEN,
    CanaryStatus.SURVIVED: Light.RED,
    CanaryStatus.NOT_RUN: Light.GREY,
}


def _demo_canary(out_dir: Path, readme: Path | None, gpu: bool) -> int:
    if gpu:
        require_gpu("demo-canary --gpu", instead="drop --gpu to run the CPU canaries")
    with contextlib.redirect_stdout(io.StringIO()):  # the model library prints device chatter
        matrix = run_all_canaries(CANARY_SPEC, gpu)
    write_kill_matrix(matrix, out_dir / "kill_matrix.json", readme)
    _emit(f"   {'bug':<28} {'expected stage':<18} {'status':<9} detail")
    for r in matrix:
        mark = _CANARY_LIGHT[r.status].mark
        line = f"{r.bug.name.lower():<28} {r.expected.name:<18} {r.status.value:<9} {r.detail}"
        _emit(f"{mark} {line}")
    return 1 if any(r.status is CanaryStatus.SURVIVED for r in matrix) else 0


def _list_backends() -> int:
    for name, source in backend_sources().items():
        _emit(f"{name.value:<24} {source}")
    return 0


def _bench(args: argparse.Namespace) -> int:
    settings = BenchSettings(
        trainer=args.trainer,
        baseline=args.baseline,
        n_seeds=args.seeds,
        n_rounds=3 if args.full else args.rounds,
        n_steps=10_000 if args.full else args.steps,
        certified=args.certified,
        certified_config=args.certified_config,
    )
    try:
        report = run_bench(settings)
    except RuntimeError as err:
        if torch.cuda.is_available():
            raise
        raise UsageError(
            f"no CUDA GPU is visible ({err}); bench needs one for a GPU trainer."
            " Pass a CPU trainer and `--baseline cpu` to run on the CPU."
        ) from err
    _emit(format_report(report))
    return 1 if report.is_noisy else 0


def _check_backend(args: argparse.Namespace) -> int:
    hint = "check a CPU trainer, without --device cuda"
    if args.device == "cuda":
        require_gpu("check-backend --device cuda", instead=hint)
    results = run_check(args.backend, Device(args.device))
    if CUDA_MISSING_TEXT in format_json(results):
        require_gpu(f"trainer {args.backend!r}", instead=hint)
    if args.json:
        _emit(format_json(results))
    else:
        for line in format_lines(results):
            _emit(line)
    return 1 if any(r.outcome is Outcome.UNMET for r in results) else 0


def _add_certify(certify: argparse.ArgumentParser) -> None:
    certify.set_defaults(certify_parser=certify)  # its own usage line on a bad flag mix
    mode = certify.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu", action="store_true", help="CPU smoke (S1-S4)")
    mode.add_argument("--gpu", action="store_true", help="every trainer, S0-S4 (needs the 4090)")
    certify.add_argument("--sm-mhz", type=int, default=None, help="lock the SM clock (root)")
    certify.add_argument(
        "--no-clock-lock",
        action="store_true",
        help="--gpu only: SM clock stays unlocked (waives clocks_locked, named in the report)",
    )
    certify.add_argument(
        "--reuse-results",
        type=Path,
        default=None,
        help="--gpu only: prior results.json; its passed S1-S4 verdicts are kept, the rest run",
    )
    certify.add_argument(
        "--waive",
        action="append",
        choices=[c.value for c in PreflightCheck],
        default=[],
        help="--gpu only: skip this S0 condition; the report names every waived one",
    )
    _add_certify_scope(certify)


def _add_certify_scope(certify: argparse.ArgumentParser) -> None:
    """What a certify run covers and where it writes."""
    certify.add_argument(
        "--stage",
        action="append",
        default=[],
        metavar="S",
        help="run only this stage (S0-S4; repeatable); the report (S8) always runs",
    )
    certify.add_argument(
        "--trainer",
        action="append",
        default=[],
        metavar="TRAINER",
        help="grade this trainer (repeatable): a name from `cgeval backends` or module:Class; "
        "the reference trainers always run",
    )
    certify.add_argument(
        "--out",
        type=Path,
        default=None,
        help="results folder (default: runs/<config stem>-cpu|gpu, or runs/cpu-smoke|gpu)",
    )
    certify.add_argument("--config", type=Path, default=None, help="TOML run config")
    certify.add_argument(
        "--checkpoint-every-min",
        type=float,
        default=None,
        help="save each CPU-trainer seed every N minutes under <out>/checkpoints and resume",
    )


def _add_demo_canary(demo: argparse.ArgumentParser) -> None:
    demo.add_argument(
        "--out", type=Path, default=Path("runs/demo-canary"), help="kill_matrix.json dir"
    )
    demo.add_argument(
        "--readme", type=Path, default=None, help="refresh the kill-matrix block of this README"
    )
    demo.add_argument("--gpu", action="store_true", help="also run the canaries that need a GPU")


def _add_bench(bench: argparse.ArgumentParser) -> None:
    bench.add_argument("trainer", help="a name from 'cgeval backends' or module:Class")
    bench.add_argument("--baseline", default=None, help="default: eager_gpu, or cpu with no GPU")
    bench.add_argument("--seeds", type=int, default=2, help="seeds trained per run")
    bench.add_argument("--rounds", type=int, default=3, help="timed rounds")
    bench.add_argument("--steps", type=int, default=200, help="steps per seed")
    bench.add_argument("--full", action="store_true", help="10000 steps, the full-length run")
    bench.add_argument(
        "--certified",
        type=Path,
        default=None,
        help="a certify results.json: no number unless S1-S4 are green for both trainers",
    )
    bench.add_argument(
        "--certified-config",
        type=Path,
        default=None,
        help="the --config that certify run used (run length and seeds may differ from bench's)",
    )


def _add_full_run(full: argparse.ArgumentParser) -> None:
    full.add_argument("--out", type=Path, default=Path("runs/full-run"), help="full_run.md dir")
    full.add_argument("--config", type=Path, default=None, help="default: the certified spec")
    full.add_argument("--trainer", action="append", default=[], help="default: every CUDA trainer")


def _add_check_backend(check: argparse.ArgumentParser) -> None:
    check.add_argument("backend", help="a name from 'cgeval backends' or module:Class")
    check.add_argument("--device", choices=[d.value for d in Device], default="cpu")
    check.add_argument("--json", action="store_true", help="machine-readable output for CI")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cgeval")
    parser.add_argument(
        "--verbose", action="store_true", help="show the traceback of an error, not one line"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    raw = argparse.RawDescriptionHelpFormatter
    _add_certify(
        sub.add_parser(
            "certify",
            help="run the certification stages (S0 to S4) on the trainers",
            epilog=_CERTIFY_EXAMPLES,
            formatter_class=raw,
        )
    )
    _add_demo_canary(
        sub.add_parser(
            "demo-canary",
            help="print the planted-bug kill matrix",
            epilog=_DEMO_EXAMPLES,
            formatter_class=raw,
        )
    )
    sub.add_parser("backends", help="list the trainers this install can run")
    _add_bench(
        sub.add_parser(
            "bench",
            help="time a trainer against an eager baseline (a speed guide, not a certificate)",
            description="Example: cgeval bench my_package.trainer:MyTrainer",
        )
    )
    _add_check_backend(
        sub.add_parser(
            "check-backend",
            help="run the backend contract kit (R1-R9) on a trainer",
            description="Example: cgeval check-backend my_package.trainer:MyTrainer",
        )
    )
    _add_full_run(
        sub.add_parser(
            "full-run",
            help="compare full training runs with eager GPU, for you to judge (needs the 4090)",
        )
    )
    return parser


def app(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    args = _build_parser().parse_args(argv)
    try:
        return _dispatch(args)
    except GPUBusyError as err:
        if args.verbose:
            raise
        sys.stderr.write(f"cgeval: error: {err}\n")
        return _ERROR_EXIT
    except CgevalError as err:
        if args.verbose:
            raise
        sys.stderr.write(f"cgeval: error: {err}\n")
        return _USAGE_EXIT if isinstance(err, UsageError) else _ERROR_EXIT


def _default_out(args: argparse.Namespace) -> Path:
    """Results land beside their own config: runs/<config stem>-<mode>, so two configs never mix."""
    mode = "gpu" if args.gpu else "cpu"
    if args.config is None:
        return Path("runs/gpu" if args.gpu else "runs/cpu-smoke")
    return Path("runs") / f"{args.config.stem}-{mode}"


def _full_run(args: argparse.Namespace) -> int:
    spec = NANDA_SPEC if args.config is None else load_config(args.config).to_spec()
    refs = cast("list[str]", args.trainer)
    for row in compare_full_runs(args.out, spec, tuple(resolve_trainer(r) for r in refs)):
        _emit(f"{row.trainer.value}: {row.summary}")
    return 0


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "full-run":
        return _full_run(args)
    if args.command == "demo-canary":
        return _demo_canary(args.out, args.readme, args.gpu)
    if args.command == "backends":
        return _list_backends()
    if args.command == "check-backend":
        return _check_backend(args)
    if args.command == "bench":
        return _bench(args)
    certify_parser = cast("argparse.ArgumentParser", args.certify_parser)
    if args.cpu and args.sm_mhz is not None:
        certify_parser.error("--sm-mhz is for --gpu only")
    if args.cpu and (args.waive or args.no_clock_lock or args.reuse_results):
        certify_parser.error("--waive, --no-clock-lock and --reuse-results are for --gpu only")
    if args.no_clock_lock and args.sm_mhz is not None:
        certify_parser.error("--no-clock-lock contradicts --sm-mhz")
    config = None if args.config is None else load_config(args.config)
    spec = NANDA_SPEC if config is None else config.to_spec()
    cli_trainers = cast("list[str]", args.trainer)
    # --trainer beats the config
    trainer_refs = cli_trainers or (() if config is None else config.trainers)
    out_dir = args.out or _default_out(args)
    policy = None
    if args.checkpoint_every_min is not None:
        policy = CheckpointPolicy(out_dir / "checkpoints", args.checkpoint_every_min * 60.0)
    selection = Selection(parse_stages(args.stage), tuple(resolve_trainer(r) for r in trainer_refs))
    if args.gpu:
        names = [*args.waive, *([PreflightCheck.CLOCKS_LOCKED.value] if args.no_clock_lock else [])]
        waived = frozenset(PreflightCheck(v) for v in names)
        options = GpuOptions(_PrintSink(), waived, policy, args.reuse_results, selection)
        results = certify_gpu(out_dir, args.sm_mhz, spec, options)
    else:
        results = certify_cpu(out_dir, spec, policy, _PrintSink(), selection)
    return render_summary(make_console(), results)
