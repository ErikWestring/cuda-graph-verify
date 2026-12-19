"""Fail on any suppression comment under src/ that the allowlist does not name.

Runs the semgrep rule ``semgrep/suppression_comments.yml`` (with ``--disable-nosem`` so a
``nosemgrep`` comment cannot hide its own hit) and compares every hit, keyed by file, line and the
exact suppression text, against ``scripts/suppression_allowlist.json``. Exit 1 on an unlisted hit,
on a stale entry that no longer matches a hit, or when the allowlist holds more than
``MAX_ENTRIES`` entries.

Usage: python scripts/check_suppression_allowlist.py
"""

import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["MAX_ENTRIES", "Allowlist", "Hit", "compare", "main"]

MAX_ENTRIES = 25
_SEMGREP_VERSION = "1.186.0"  # keep in step with the Makefile
_ROOT = Path(__file__).resolve().parent.parent
_RULE = _ROOT / "semgrep" / "suppression_comments.yml"
_ALLOWLIST = _ROOT / "scripts" / "suppression_allowlist.json"

type Hit = tuple[str, int, str]


class _Entry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    file: str
    line: int = Field(gt=0)
    rule: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class Allowlist(BaseModel):
    """The allowlist file: a comment and one reasoned entry per allowed suppression."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    comment: str = Field(alias="_comment", min_length=1)
    entries: tuple[_Entry, ...]


def compare(hits: set[Hit], allowlist: Allowlist) -> list[str]:
    """Every problem: too many entries, duplicates, unlisted hits and stale entries."""
    allowed = [(e.file, e.line, e.rule) for e in allowlist.entries]
    problems: list[str] = []
    if len(allowed) > MAX_ENTRIES:
        problems.append(f"allowlist holds {len(allowed)} entries, the cap is {MAX_ENTRIES}")
    if len(set(allowed)) != len(allowed):
        problems.append("allowlist holds duplicate entries")
    problems += [f"unlisted {f}:{n} {r}" for f, n, r in sorted(hits - set(allowed))]
    problems += [f"stale entry {f}:{n} {r}" for f, n, r in sorted(set(allowed) - hits)]
    return problems


class _Position(BaseModel):
    line: int
    offset: int


class _Result(BaseModel):
    path: str
    start: _Position
    end: _Position


class _Report(BaseModel):
    results: tuple[_Result, ...]
    errors: tuple[dict[str, object], ...]


def _semgrep_hits() -> set[Hit]:
    # semgrep runs through uvx, outside uv.lock, because its pinned dependencies carry open CVEs.
    cmd = ["uvx", "--from", f"semgrep=={_SEMGREP_VERSION}", "semgrep"]
    cmd += ["--config", str(_RULE), "--disable-nosem", "--metrics", "off"]
    cmd.append("--disable-version-check")  # the online check can stall for minutes
    done = subprocess.run(
        [*cmd, "--json", "--quiet", "src"], cwd=_ROOT, capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        raise SystemExit(f"semgrep failed (rc={done.returncode}): {done.stderr.strip()[-2000:]}")
    report = _Report.model_validate_json(done.stdout)
    if report.errors:
        raise SystemExit(f"semgrep reported errors: {report.errors}")
    hits: set[Hit] = set()
    for result in report.results:
        raw = (_ROOT / result.path).read_bytes()
        text = raw[result.start.offset : result.end.offset].decode("utf-8")
        hits.add((result.path, result.start.line, text))
    return hits


def main() -> int:
    allowlist = Allowlist.model_validate_json(_ALLOWLIST.read_text(encoding="utf-8"))
    problems = compare(_semgrep_hits(), allowlist)
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
