"""The ``docs/extending.md`` Quickstart runs as written, from a fresh clone, on a CPU.

A reader who follows the page must reach a green run: every ``sh`` block under ``## Quickstart``
is run in order and has to exit 0. The run is long (``uv sync``), so the test is ``e2e``.
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).parents[2]
_MAX_TOTAL_S = 480.0  # catches a hang; about 80 s on a desktop, far slower on a CI runner
_SH_BLOCK = re.compile(r"```sh\n(.*?)```", re.DOTALL)


def _quickstart_blocks(text: str) -> list[str]:
    section = text.split("## Quickstart", 1)[1].split("\n## ", 1)[0]
    return _SH_BLOCK.findall(section)


_GPU_FLAG = " --device cuda"


def _clean_env() -> dict[str, str]:
    # conftest.py pins the suite to one thread; a reader's shell does not, and certify needs more
    dropped = {"VIRTUAL_ENV", "PYTHONPATH", "OMP_NUM_THREADS", "MKL_NUM_THREADS"}
    dropped.add("OPENBLAS_NUM_THREADS")
    env = {k: v for k, v in os.environ.items() if k not in dropped}
    env["CUDA_VISIBLE_DEVICES"] = ""  # the Quickstart is the CPU path; never touch a GPU
    return env


def test_the_quickstart_has_a_shell_block() -> None:
    blocks = _quickstart_blocks((_REPO / "docs" / "extending.md").read_text(encoding="utf-8"))
    assert blocks
    assert "check-backend" in blocks[0]


@pytest.mark.e2e
@pytest.mark.timeout(int(_MAX_TOTAL_S) + 60)
def test_the_quickstart_runs_from_a_fresh_clone(tmp_path: Path) -> None:
    clone = tmp_path / "clone"
    _ = subprocess.run(
        ["git", "clone", "--quiet", f"file://{_REPO}", str(clone)], check=True, timeout=60
    )
    blocks = _quickstart_blocks((clone / "docs" / "extending.md").read_text(encoding="utf-8"))
    for block in blocks:
        # the GPU is hidden, so a block with --device cuda follows its own "no GPU" note
        assert _GPU_FLAG not in block or "no GPU: drop --device" in block
        cpu_block = block.replace(_GPU_FLAG, "")
        done = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", cpu_block],
            cwd=clone,
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=_MAX_TOTAL_S,
            check=False,
        )
        assert done.returncode == 0, f"{block}\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}"
