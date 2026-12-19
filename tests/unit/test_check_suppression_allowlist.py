import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from check_suppression_allowlist import MAX_ENTRIES, Allowlist, Hit, compare, main

_HIT: Hit = ("src/cgeval/core/_src_x.py", 3, "type: ignore[attr-defined]")


def _allowlist(hits: list[Hit]) -> Allowlist:
    return Allowlist.model_validate(
        {
            "_comment": "test",
            "entries": [
                {"file": f, "line": n, "rule": r, "reason": "stub gap"} for f, n, r in hits
            ],
        }
    )


def test_listed_hits_pass() -> None:
    assert compare({_HIT}, _allowlist([_HIT])) == []


def test_an_unlisted_hit_fails() -> None:
    other: Hit = ("src/cgeval/core/own.py", 9, "noqa: E501")
    assert compare({_HIT, other}, _allowlist([_HIT])) == [f"unlisted {other[0]}:9 noqa: E501"]


def test_a_second_suppression_on_an_allowed_line_fails() -> None:
    extra: Hit = (_HIT[0], _HIT[1], "pyright: ignore[reportAny]")
    assert compare({_HIT, extra}, _allowlist([_HIT])) == [
        f"unlisted {_HIT[0]}:3 pyright: ignore[reportAny]"
    ]


def test_a_stale_entry_fails() -> None:
    assert compare(set(), _allowlist([_HIT])) == [f"stale entry {_HIT[0]}:3 {_HIT[2]}"]


def test_more_entries_than_the_cap_fails_even_when_all_match() -> None:
    hits = [(f"src/cgeval/core/_src_{i}.py", 1, "type: ignore") for i in range(MAX_ENTRIES + 1)]
    problems = compare(set(hits), _allowlist(hits))
    assert problems == [f"allowlist holds {MAX_ENTRIES + 1} entries, the cap is {MAX_ENTRIES}"]


def test_an_entry_without_a_reason_is_refused() -> None:
    with pytest.raises(ValueError, match="reason"):
        _ = Allowlist.model_validate(
            {"_comment": "t", "entries": [{"file": "f", "line": 1, "rule": "r", "reason": ""}]}
        )


def test_the_repo_allowlist_matches_the_tree() -> None:
    assert main() == 0
