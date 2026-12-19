"""parse_nsys_stats on a committed ``nsys stats`` fixture, and profile_window's failure paths."""

from pathlib import Path

import pytest

from cgeval.adapters import profiler
from cgeval.adapters.profiler import parse_nsys_stats, profile_window
from cgeval.core.errors import EnvProbeError

_FIXTURES = Path(__file__).parent.parent / "fixtures"
_KERNELS = (_FIXTURES / "nsys_cuda_gpu_kern_sum.csv").read_text()
_API = (_FIXTURES / "nsys_cuda_api_sum.csv").read_text()


def test_parse_sums_kernels_and_counts_launch_calls() -> None:
    summary = parse_nsys_stats(_KERNELS, _API)
    assert summary.kernel_instances > 0
    assert summary.kernel_total_ns > 0
    assert summary.graph_launch_calls == 400  # cudaGraphLaunch_v10000 row of the fixture
    assert summary.kernel_launch_calls == 6068  # cudaLaunchKernel row of the fixture
    assert summary.kernel_launch_api_ns == 17403676  # its Total Time (ns)


def test_parse_counts_only_host_blocking_api_calls() -> None:
    summary = parse_nsys_stats(_KERNELS, _API)
    assert summary.sync_calls == (("cudaDeviceSynchronize", 11),)  # the one sync row of the fixture


def test_a_blocking_copy_counts_as_a_sync_and_an_async_copy_does_not() -> None:
    header = (
        "Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name"
    )
    rows = [
        "1,10,3,1,1,1,1,0,cudaMemcpy",
        "1,10,5,1,1,1,1,0,cudaMemcpyAsync",
        "1,10,2,1,1,1,1,0,cudaStreamSynchronize",
    ]
    api = "\n".join([header, *rows])
    assert parse_nsys_stats(_KERNELS, api).sync_calls == (
        ("cudaMemcpy", 3),
        ("cudaStreamSynchronize", 2),
    )


def test_parse_keeps_the_top_kernels_by_total_time() -> None:
    summary = parse_nsys_stats(_KERNELS, _API)
    totals = [k.total_ns for k in summary.top_kernels]
    assert totals == sorted(totals, reverse=True)
    assert len(summary.top_kernels) <= 5


def test_parse_skips_text_before_the_header() -> None:
    noisy = "Processing [x.sqlite]...\n\n" + _KERNELS
    assert parse_nsys_stats(noisy, _API) == parse_nsys_stats(_KERNELS, _API)


def test_parse_refuses_output_without_a_header() -> None:
    with pytest.raises(EnvProbeError, match="header"):
        parse_nsys_stats("no table here", _API)


def test_parse_refuses_a_table_missing_a_column() -> None:
    with pytest.raises(EnvProbeError, match="columns"):
        parse_nsys_stats("Time (%),Name\n50.0,k\n", _API)


def test_profile_window_raises_when_nsys_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(EnvProbeError, match="nsys"):
        profile_window(["python", "-c", "pass"], tmp_path / "out")


def test_profile_window_runs_profile_then_both_stats_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def fake(argv: list[str]) -> str:
        calls.append(argv)
        return _KERNELS if "cuda_gpu_kern_sum" in argv else _API

    monkeypatch.setattr(profiler, "_run", fake)
    summary = profile_window(["python", "w.py"], tmp_path / "out")
    assert [c[1] for c in calls] == ["profile", "stats", "stats"]
    assert "--capture-range=cudaProfilerApi" in calls[0]
    assert summary.graph_launch_calls == 400


def test_run_returns_stdout_of_a_real_command() -> None:
    assert profiler._run(["python3", "-c", "print('ok')"]).strip() == "ok"
