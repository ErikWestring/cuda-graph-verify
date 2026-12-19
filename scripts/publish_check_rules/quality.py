"""The quality report is generated: its recorded source digest must match the tree."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from publish_check_rules.context import Context
from publish_check_rules.model import Check, Hit, Scan

__all__ = ["DIGEST_PATTERN", "QUALITY_DOC", "checks", "source_digest"]

QUALITY_DOC = "docs/quality.md"
GENERATOR = "scripts/make_quality.py"
DIGEST_PATTERN = re.compile(r"<!-- source-digest: ([0-9a-f]{64}) -->")
_SOURCE_GLOBS = ("src/**/*.py", "tests/**/*.py", ".semgrep/*.yml", "pyproject.toml")


def source_digest(root: Path) -> str:
    """SHA-256 over the files the report measures, in a stable order."""
    digest = hashlib.sha256()
    paths = sorted({p for pattern in _SOURCE_GLOBS for p in root.glob(pattern) if p.is_file()})
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def scan_quality_fresh(ctx: Context) -> Scan:
    if not (ctx.root / GENERATOR).is_file():
        return Scan(0, note="no quality generator in this repository")
    path = ctx.root / QUALITY_DOC
    if not path.is_file():
        return Scan(0, (Hit(QUALITY_DOC, 0, "QUALITY-MISSING", "run `make quality`"),))
    found = DIGEST_PATTERN.search(path.read_text(encoding="utf-8"))
    if found is None:
        return Scan(1, (Hit(QUALITY_DOC, 0, "QUALITY-DIGEST", "no source digest recorded"),))
    if found.group(1) != source_digest(ctx.root):
        return Scan(1, (Hit(QUALITY_DOC, 0, "QUALITY-STALE", "run `make quality`"),))
    return Scan(1)


def checks() -> tuple[Check, ...]:
    return (
        Check(
            "QUALITY-FRESH",
            "docs",
            "docs/quality.md matches the code it measures",
            scan_quality_fresh,
        ),
    )
