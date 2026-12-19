"""The built wheel and sdist hold what a user needs and nothing a run produced."""

from __future__ import annotations

import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

from publish_check_rules.context import Context
from publish_check_rules.model import Check, Hit, PublishCheckError, Scan

__all__ = ["checks", "sdist_problems", "wheel_problems"]

_BUILD_TIMEOUT_S = 300
_PACKAGE_DIR = "src/cgeval"
_WHEEL_FORBIDDEN = ("tests/", "results/", "cache/", "docs/", "scripts/", ".github/")
_SDIST_FORBIDDEN = ("results/", "cache/", ".venv/", ".git/")
_SDIST_REQUIRED = ("LICENSE", "README.md", "pyproject.toml")
_SDIST_MAX_MEMBER_BYTES = 5_000_000


def wheel_problems(members: list[str], package: str) -> list[str]:
    """What is wrong with a wheel's file list: stray directories, no package, no py.typed."""
    problems = [f"wheel contains {m}" for m in members if m.startswith(_WHEEL_FORBIDDEN)]
    if f"{package}/py.typed" not in members:
        problems.append("wheel lacks py.typed")
    if not any(m.startswith(f"{package}/") for m in members):
        problems.append(f"wheel lacks the {package} package")
    return problems


def sdist_problems(members: dict[str, int]) -> list[str]:
    """What is wrong with an sdist: run output, missing top files, oversize members."""
    names = {n.split("/", 1)[1] for n in members if "/" in n}
    problems = [f"sdist contains {n}" for n in sorted(names) if n.startswith(_SDIST_FORBIDDEN)]
    problems += [f"sdist lacks {need}" for need in _SDIST_REQUIRED if need not in names]
    problems += [
        f"sdist member {n} is {size} bytes"
        for n, size in sorted(members.items())
        if size > _SDIST_MAX_MEMBER_BYTES
    ]
    return problems


def _build(root: Path, out_dir: Path) -> None:
    try:
        done = subprocess.run(
            ["uv", "build", "--out-dir", str(out_dir)],
            capture_output=True,
            text=True,
            check=False,
            timeout=_BUILD_TIMEOUT_S,
            cwd=root,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PublishCheckError(f"uv build could not run: {exc}") from exc
    if done.returncode != 0:
        raise PublishCheckError(
            f"uv build failed ({done.returncode}): {done.stderr.strip()[-300:]}"
        )


def scan_package(ctx: Context) -> Scan:
    if shutil.which("uv") is None or not ctx.external:
        return Scan(0, note="uv not installed or external tools disabled; package not built")
    package = Path(_PACKAGE_DIR).name
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        _build(ctx.root, out_dir)
        wheel = next(out_dir.glob("*.whl"))
        sdist = next(out_dir.glob("*.tar.gz"))
        with zipfile.ZipFile(wheel) as zf:
            wheel_issues = wheel_problems(zf.namelist(), package)
        with tarfile.open(sdist) as tf:
            sdist_issues = sdist_problems({m.name: m.size for m in tf.getmembers() if m.isfile()})
    hits = tuple(
        Hit("pyproject.toml", 0, "PKG-CONTENTS", p) for p in [*wheel_issues, *sdist_issues]
    )
    return Scan(2, hits, note="uv build ran")


def checks() -> tuple[Check, ...]:
    return (Check("PKG-CONTENTS", "config", "wheel and sdist contents", scan_package),)
