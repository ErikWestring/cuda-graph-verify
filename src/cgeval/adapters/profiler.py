"""Nsight Systems profile of one capture window, and the parser for its ``nsys stats`` CSV.

``profile_window`` runs a command under ``nsys profile``. The command opens its window with
``torch.cuda.profiler.start()`` and closes it with ``stop()``, so warm-up and setup stay out of the
trace. ``parse_nsys_stats`` turns the kernel and API summary tables into an ``NsysSummary``: how
many kernels the GPU ran, how many launch calls the CPU made and how many of those were graph
launches. A graph lane replaces thousands of kernel launches with one graph launch per step.
nsys only; ncu is out of scope.
"""

import csv
import io
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from cgeval.core.errors import EnvProbeError

__all__ = ["KernelRow", "NsysSummary", "parse_nsys_stats", "profile_window"]

_NSYS_TIMEOUT_S = 600.0
_KERNEL_REPORT = "cuda_gpu_kern_sum"
_API_REPORT = "cuda_api_sum"
_GRAPH_LAUNCH = "cudaGraphLaunch"
_KERNEL_LAUNCH = "cudaLaunchKernel"
_TOP_KERNELS = 5


@dataclass(frozen=True)
class KernelRow:
    """One row of the GPU kernel summary: a kernel name, its instance count and its total time."""

    name: str
    instances: int
    total_ns: int


@dataclass(frozen=True)
class NsysSummary:
    """What one capture window did on the GPU and on the launching CPU thread."""

    kernel_instances: int
    kernel_total_ns: int
    kernel_launch_calls: int
    kernel_launch_api_ns: int  # CPU time the launching thread spent inside cudaLaunchKernel
    graph_launch_calls: int
    sync_calls: tuple[tuple[str, int], ...]  # host-blocking API calls: (name, count)
    top_kernels: tuple[KernelRow, ...]


def _rows(table_csv: str, required: Sequence[str]) -> list[dict[str, str]]:
    """Rows of an ``nsys stats`` CSV table, skipping any text before its header line."""
    lines = table_csv.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("Time (%)")), None)
    if start is None:
        raise EnvProbeError("nsys stats output has no 'Time (%)' header line")
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))
    missing = [name for name in required if rows and name not in rows[0]]
    if missing:
        raise EnvProbeError(f"nsys stats table lacks columns {missing}")
    return rows


def _calls(api_rows: list[dict[str, str]], prefix: str) -> int:
    """Total call count of every API row whose name starts with ``prefix`` (versioned names)."""
    return sum(int(row["Num Calls"]) for row in api_rows if row["Name"].startswith(prefix))


def _api_ns(api_rows: list[dict[str, str]], prefix: str) -> int:
    """Total CPU time of every API row whose name starts with ``prefix`` (versioned names)."""
    return sum(int(row["Total Time (ns)"]) for row in api_rows if row["Name"].startswith(prefix))


def _is_host_sync(api_name: str) -> bool:
    """True for a CUDA API call that blocks the host: any ``*Synchronize`` or a blocking copy."""
    if "Synchronize" in api_name:
        return True
    return api_name.startswith("cudaMemcpy") and "Async" not in api_name


def _sync_calls(api_rows: list[dict[str, str]]) -> tuple[tuple[str, int], ...]:
    """The host-synchronising API calls of the window as ``(api name, call count)``, by count."""
    found = [(r["Name"], int(r["Num Calls"])) for r in api_rows if _is_host_sync(r["Name"])]
    return tuple(sorted(found, key=lambda item: item[1], reverse=True))


def parse_nsys_stats(kernel_csv: str, api_csv: str) -> NsysSummary:
    """Summarise the ``cuda_gpu_kern_sum`` and ``cuda_api_sum`` CSV tables of one window."""
    kernels = [
        KernelRow(r["Name"], int(r["Instances"]), int(r["Total Time (ns)"]))
        for r in _rows(kernel_csv, ("Name", "Instances", "Total Time (ns)"))
    ]
    api_rows = _rows(api_csv, ("Name", "Num Calls", "Total Time (ns)"))
    top = sorted(kernels, key=lambda k: k.total_ns, reverse=True)[:_TOP_KERNELS]
    return NsysSummary(
        kernel_instances=sum(k.instances for k in kernels),
        kernel_total_ns=sum(k.total_ns for k in kernels),
        kernel_launch_calls=_calls(api_rows, _KERNEL_LAUNCH),
        kernel_launch_api_ns=_api_ns(api_rows, _KERNEL_LAUNCH),
        graph_launch_calls=_calls(api_rows, _GRAPH_LAUNCH),
        sync_calls=_sync_calls(api_rows),
        top_kernels=tuple(top),
    )


def _run(argv: Sequence[str]) -> str:
    """Run one nsys command and return its stdout; any failure raises."""
    try:
        done = subprocess.run(
            argv, capture_output=True, text=True, check=True, timeout=_NSYS_TIMEOUT_S
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise EnvProbeError(f"{argv[0]} failed: {exc}") from exc
    return done.stdout


def profile_window(command: Sequence[str], out_dir: Path) -> NsysSummary:
    """Run ``command`` under nsys, capture only its profiler-API window, and summarise it.

    ``command`` must call ``torch.cuda.profiler.start()`` and ``stop()`` around the window.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / "window.nsys-rep"
    _ = _run(
        [
            "nsys",
            "profile",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "--force-overwrite=true",
            "--output",
            str(report),
            *command,
        ]
    )
    stats = ["nsys", "stats", "--format", "csv", "--force-export=true"]
    kernel_csv = _run([*stats, "--report", _KERNEL_REPORT, str(report)])
    api_csv = _run([*stats, "--report", _API_REPORT, str(report)])
    return parse_nsys_stats(kernel_csv, api_csv)
