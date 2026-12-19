"""Nsight Systems profile of the GPU lanes over the same short training window.

Parent mode (no ``--child``): runs ``nsys`` once per lane through ``profile_window`` and writes
``results/profile/<lane>/summary.json``. Child mode (``--child LANE``): builds the lane, trains once
to warm up, then trains again inside ``torch.cuda.profiler.start()/stop()`` so only that window is
captured, and writes the window's wall time next to the trace. The launch share of a step is the
CPU time inside ``cudaLaunchKernel`` over that wall time; nsys tracing adds to both, so read it as
an estimate. nsys only; run it with ``CUDA_VISIBLE_DEVICES`` set to the 4090.

    uv run python scripts/profile_lanes.py [--lanes eager_gpu]
"""

import argparse
import dataclasses
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from cgeval.adapters.profiler import profile_window
from cgeval.app.api import NANDA_SPEC
from cgeval.app.registry import build_backend
from cgeval.core.ports import BackendName, MemorySink
from cgeval.core.spec import SeedPlan

_LANES = (BackendName.EAGER_GPU, BackendName.CUDAGRAPH, BackendName.VECTORIZED)
_STEPS = 200
_NAME_MAX_CHARS = 120
_SEEDS = tuple(range(1000, 1002))
_OUT = Path("results/profile")
_WALL_FILE = "window_wall_ns.txt"


def _child(lane: BackendName) -> None:
    spec = replace(NANDA_SPEC, n_steps=_STEPS, metrics_every_steps=_STEPS, flush_every_steps=_STEPS)
    backend = build_backend(lane, spec, SeedPlan().split)
    _ = backend.train(_SEEDS, MemorySink())
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    started_ns = time.perf_counter_ns()
    _ = backend.train(_SEEDS, MemorySink())
    torch.cuda.synchronize()
    wall_ns = time.perf_counter_ns() - started_ns
    torch.cuda.profiler.stop()
    _ = (_OUT / lane.value / _WALL_FILE).write_text(f"{wall_ns}\n")


def _window_wall_ns(out_dir: Path) -> int:
    """The child's timed window, read back and removed; a missing or bad file raises."""
    path = out_dir / _WALL_FILE
    wall_ns = int(path.read_text().strip())
    path.unlink()
    if wall_ns <= 0:
        raise ValueError(f"{path}: window wall time {wall_ns} ns is not positive")
    return wall_ns


def _parent(lanes: tuple[BackendName, ...]) -> None:
    for lane in lanes:
        command = [sys.executable, __file__, "--child", lane.value]
        summary = profile_window(command, _OUT / lane.value)
        wall_ns = _window_wall_ns(_OUT / lane.value)
        steps = _STEPS * len(_SEEDS)
        row = {
            "lane": lane.value,
            "window": f"{len(_SEEDS)} seeds x {_STEPS} steps after one warm-up run",
            "kernel_launches_per_seed_step": summary.kernel_launch_calls / steps,
            "graph_launches_per_seed_step": summary.graph_launch_calls / steps,
            "host_syncs_per_seed_step": sum(n for _, n in summary.sync_calls) / steps,
            "gpu_kernel_instances": summary.kernel_instances,
            "gpu_kernel_total_ns": summary.kernel_total_ns,
            # Seconds, not ns: a ten-digit ns count reads as an epoch time to publish_check.
            "window_wall_s": wall_ns / 1e9,
            "kernel_launch_share_of_step": summary.kernel_launch_api_ns / wall_ns,
            **dataclasses.asdict(summary),
        }
        # Templated C++ kernel names run past publish_check's string limit; the head names them.
        row["top_kernels"] = [
            {**dataclasses.asdict(k), "name": k.name[:_NAME_MAX_CHARS]} for k in summary.top_kernels
        ]
        out_dir = _OUT / lane.value
        (out_dir / "summary.json").write_text(json.dumps(row, indent=2) + "\n")
        # The raw trace and its sqlite export hold host paths; only the parsed summary is kept.
        for raw in (*out_dir.glob("*.nsys-rep"), *out_dir.glob("*.sqlite")):
            raw.unlink()
        print(
            f"{lane.value}: {summary.kernel_launch_calls} launches, {summary.graph_launch_calls} graph, "
            f"{row['host_syncs_per_seed_step']:.3f} host syncs per seed-step, "
            f"launch share {row['kernel_launch_share_of_step']:.3f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--child", default=None, help="internal: run one lane inside the window")
    ap.add_argument(
        "--lanes", nargs="+", default=[lane.value for lane in _LANES], help="lanes to profile"
    )
    args = ap.parse_args()
    if args.child is None:
        _parent(tuple(BackendName(name) for name in args.lanes))
        return
    _child(BackendName(args.child))


if __name__ == "__main__":
    main()
