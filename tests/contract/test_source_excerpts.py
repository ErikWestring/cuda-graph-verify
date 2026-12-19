"""Every excerpt has the code lines of its manifest entry and of the pinned source.

The hash covers comment-stripped code lines (comments with local tracker ids were scrubbed).

The source leg runs when ``CGEVAL_SOURCE_REPO`` points at a reference-trainer checkout (check.sh
sets it when the checkout sits next to this repo); without it only the manifest leg can run.
"""

import os
from pathlib import Path

import pytest

from cgeval.adapters.source_excerpts import (
    END_MARKER,
    MANIFEST_NAME,
    Excerpt,
    Manifest,
    load_manifest,
    read_region,
    sha256_code_lines,
    source_lines,
)

_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST = load_manifest(_ROOT / MANIFEST_NAME)
_BEGIN_PREFIX = "# >>> source "


def _lines(target: str) -> list[str]:
    return (_ROOT / target).read_text(encoding="utf-8").splitlines(keepends=True)


def module_problems(module_lines: list[str], listed_begins: set[str]) -> list[str]:
    """Unlisted excerpts, and any new code after the first excerpt, in one excerpt module."""
    problems: list[str] = []
    inside = seen_first = False
    for number, line in enumerate(module_lines, start=1):
        if line.startswith(_BEGIN_PREFIX):
            if line not in listed_begins:
                problems.append(f"line {number}: excerpt not in the manifest: {line.strip()}")
            inside = seen_first = True
        elif line == END_MARKER:
            inside = False
        elif seen_first and not inside and line.strip():
            problems.append(f"line {number}: new code after the first excerpt")
    return problems


def _ids(manifest: Manifest) -> list[str]:
    return [f"{e.source}:{e.first}-{e.last}" for e in manifest.excerpt]


@pytest.mark.parametrize("excerpt", _MANIFEST.excerpt, ids=_ids(_MANIFEST))
def test_pasted_region_matches_the_manifest(excerpt: Excerpt) -> None:
    region = read_region(_lines(excerpt.target), excerpt.begin_marker(_MANIFEST.commit))
    assert sha256_code_lines(region) == excerpt.sha256


@pytest.mark.parametrize("excerpt", _MANIFEST.excerpt, ids=_ids(_MANIFEST))
def test_manifest_matches_the_pinned_source(excerpt: Excerpt) -> None:
    source_repo = os.environ.get("CGEVAL_SOURCE_REPO")
    if not source_repo:
        pytest.skip("CGEVAL_SOURCE_REPO is not set; the source checkout is absent")
    lines = source_lines(_ROOT / source_repo, _MANIFEST.commit, excerpt.source)
    assert sha256_code_lines(lines[excerpt.first - 1 : excerpt.last]) == excerpt.sha256


def test_excerpt_modules_hold_only_listed_excerpts() -> None:
    listed = {e.begin_marker(_MANIFEST.commit) for e in _MANIFEST.excerpt}
    problems = [
        f"{path.relative_to(_ROOT)} {problem}"
        for path in sorted((_ROOT / "src").rglob("_src_*.py"))
        for problem in module_problems(_lines(str(path.relative_to(_ROOT))), listed)
    ]
    assert problems == []


def test_module_check_catches_an_unlisted_excerpt_and_trailing_new_code() -> None:
    begin = "# >>> source a.py:1-1 @00000000\n"
    planted = ["import torch\n", "\n", begin, "x = 1\n", END_MARKER, "\n", "y = 2\n"]
    problems = module_problems(planted, set())
    assert len(problems) == 2
    assert "not in the manifest" in problems[0]
    assert "new code" in problems[1]
    assert module_problems(planted[:6], {begin}) == []
