"""Train many seeds on one lane, ``--batch`` at a time, and record when each memorized and grokked.

Seeds are ``101 + 10 * counter`` (101, 111, 121, ...). Each batch of ``--batch`` seeds trains in
parallel inside one vectorized run on the 4090. Everything the run produces lands in one directory,
``<runs-dir>/<lane>_seeds_<stamp>/`` (default ``runs/``, git-ignored; see ``runs/README.md``):
``run.log``, ``milestones.csv`` (rewritten after every batch, so a stopped run keeps what it had),
``config.toml`` and one ``seed_<n>.npz`` per seed (final weights, AdamW moments, metric rows).

Usage: python utils/run_vec_seeds.py [--trainer vectorized] [--seeds 96] [--steps 15000] [--batch 16]
       [--config configs/nanda-113.toml] [--runs-dir runs]
Set ALLOW_BUSY_GPU=1 to run beside other processes; pin the 4090 with CUDA_VISIBLE_DEVICES.
"""

import argparse
import csv
import logging
import shutil
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray

from cgeval.adapters.config import load_config
from cgeval.app.registry import build_backend
from cgeval.core.metrics import MetricName
from cgeval.core.phase_fsm import Phase
from cgeval.core.ports import BackendName, MemorySink, RunResult
from cgeval.core.spec import SeedPlan

__all__ = ["main", "seed_for"]

_FIRST_SEED = 101
_SEED_STRIDE = 10
_NOT_REACHED = -1
_COLUMNS: tuple[str, ...] = ("seed", "memorization_step", "grok_step", "batch", "batch_wall_s")
_LOG = logging.getLogger("run_vec_seeds")


def seed_for(counter: int) -> int:
    """Seed of the ``counter``-th run: 101 + 10 x counter."""
    return _FIRST_SEED + _SEED_STRIDE * counter


def _milestone_rows(run: RunResult, batch_index: int) -> list[dict[str, int | float | str]]:
    """One CSV row per seed: the step each phase was entered, or empty when never reached."""
    rows: list[dict[str, int | float | str]] = []
    for seed, phases in zip(run.seeds, run.phases, strict=True):
        mem, grok = int(phases[Phase.MEMORIZED]), int(phases[Phase.GROKKED])
        rows.append(
            {
                "seed": seed,
                "memorization_step": mem if mem != _NOT_REACHED else "",
                "grok_step": grok if grok != _NOT_REACHED else "",
                "batch": batch_index,
                "batch_wall_s": round(run.wall_s, 2),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, int | float | str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


_savez = cast("Callable[..., None]", np.savez_compressed)  # numpy types **kwargs as allow_pickle


def _save_run(run: RunResult, out_dir: Path) -> None:
    """Keep every seed's final weights, AdamW moments and metric rows: ``seed_<n>.npz``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = [m.name for m in MetricName]
    for i, seed in enumerate(run.seeds):
        state = run.final_states[seed]
        arrays: dict[str, NDArray[np.generic]] = {
            "metric_steps": run.metrics.steps,
            "metric_values": run.metrics.values[i],
            "metric_columns": np.array(columns),
            "final_step": np.array(state.step),
        }
        for prefix, tensors in (
            ("param", state.params),
            ("adam_m", state.adam_m),
            ("adam_v", state.adam_v),
        ):
            arrays.update({f"{prefix}.{k}": v.detach().cpu().numpy() for k, v in tensors.items()})
        _savez(out_dir / f"seed_{seed}.npz", **arrays)


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("--trainer", type=BackendName, default=BackendName.VECTORIZED)
    parser.add_argument("--seeds", type=int, default=96)
    parser.add_argument("--steps", type=int, default=15_000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/seeds/nanda-113-wdspike6.toml")
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--seed-list", type=int, nargs="+", help="explicit seeds, not 101+10k")
    args = parser.parse_args(argv)
    if args.seeds < 1 or args.batch < 1 or args.steps < 1:
        parser.error("--seeds, --batch and --steps must be positive")
    return args


def _setup_logging(log_path: Path) -> None:
    handlers: list[logging.Handler] = [
        logging.FileHandler(log_path),
        logging.StreamHandler(sys.stdout),
    ]
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run every batch; return 0 when all seeds trained."""
    args = _parse(argv)
    if args.trainer is not BackendName.CPU and not torch.cuda.is_available():
        raise SystemExit("run_vec_seeds: needs a CUDA GPU and none is visible")
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    run_dir = args.runs_dir / f"{args.trainer.value}_seeds_{stamp}"
    run_dir.mkdir(parents=True)
    shutil.copy2(args.config, run_dir / "config.toml")
    log_path, csv_path = run_dir / "run.log", run_dir / "milestones.csv"
    _setup_logging(log_path)
    spec = replace(load_config(args.config).to_spec(), n_steps=int(args.steps))
    backend = build_backend(args.trainer, spec, SeedPlan().split)
    seeds = args.seed_list or [seed_for(i) for i in range(int(args.seeds))]
    _LOG.info(
        "lane=%s config=%s steps=%d seeds=%d..%d batch=%d",
        args.trainer.value,
        args.config,
        spec.n_steps,
        seeds[0],
        seeds[-1],
        args.batch,
    )
    rows: list[dict[str, int | float | str]] = []
    for batch_index, start in enumerate(range(0, len(seeds), int(args.batch))):
        batch = tuple(seeds[start : start + int(args.batch)])
        _LOG.info("batch %d: seeds %s", batch_index, list(batch))
        run = backend.train(batch, MemorySink())
        _save_run(run, run_dir)
        rows += _milestone_rows(run, batch_index)
        _write_csv(csv_path, rows)
        _LOG.info("batch %d done in %.1f s (capture %.1f s)", batch_index, run.wall_s, run.setup_s)
        for row in rows[-len(batch) :]:
            _LOG.info(
                "seed %s memorized=%s grokked=%s",
                row["seed"],
                row["memorization_step"] or "never",
                row["grok_step"] or "never",
            )
    _LOG.info("done: %d seeds; milestones in %s; log in %s", len(rows), csv_path, log_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
