import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from count_suppressions import config_suppressions

from cgeval.app.bench import RoundPlan
from cgeval.core.verdicts import Verdict

_ROOT = Path(__file__).resolve().parents[2]


def _toml(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "pyproject.toml"
    path.write_text(body, encoding="utf-8")
    return path


def test_the_repo_pyproject_holds_only_the_reasoned_suppressions() -> None:
    assert config_suppressions(_ROOT / "pyproject.toml") == []


def test_a_new_src_per_file_ignore_is_caught(tmp_path: Path) -> None:
    body = '[tool.ruff.lint.per-file-ignores]\n"src/cgeval/core/x.py" = ["PLR2004"]\n'
    assert config_suppressions(_toml(tmp_path, body)) == [
        "ruff per-file src/cgeval/core/x.py PLR2004"
    ]


def test_test_ignores_and_allowed_entries_pass(tmp_path: Path) -> None:
    body = (
        '[tool.ruff.lint]\nignore = ["D203"]\n[tool.ruff.lint.per-file-ignores]\n'
        '"tests/**" = ["S"]\n"src/cgeval/adapters/env.py" = ["S607"]\n'
    )
    assert config_suppressions(_toml(tmp_path, body)) == []


def test_a_switched_off_pyright_rule_is_caught(tmp_path: Path) -> None:
    body = "[tool.basedpyright]\nreportUnknownMemberType = false\n"
    assert config_suppressions(_toml(tmp_path, body)) == ["pyright reportUnknownMemberType = False"]


def test_verdict_values_stay_the_lower_case_member_names() -> None:
    assert [v.value for v in Verdict] == [
        "pass",
        "fail",
        "skipped_upstream_red",
        "not_applicable",
    ]


@pytest.mark.parametrize(("seeds", "n_rounds"), [((0,), 0), ((), 3)])
def test_a_round_plan_without_rounds_or_seeds_is_refused(
    seeds: tuple[int, ...], n_rounds: int
) -> None:
    with pytest.raises(ValueError, match="round"):
        RoundPlan(seeds, n_rounds, 0)
