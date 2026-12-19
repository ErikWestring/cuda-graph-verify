"""Branch rules from a repository ruleset count as branch protection; no network is used."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from publish_check_rules.settings import ruleset_protection, settings_problems

_ON = {"status": "enabled"}
_REPO: dict[str, object] = {
    "description": "KL drift of quantized LLMs",
    "topics": ["llm"],
    "has_wiki": False,
    "has_projects": False,
    "security_and_analysis": {"secret_scanning": _ON, "secret_scanning_push_protection": _ON},
}
_STATUS_RULE: dict[str, object] = {
    "type": "required_status_checks",
    "parameters": {"required_status_checks": [{"context": "check"}]},
}
_NO_FORCE_RULE: dict[str, object] = {"type": "non_fast_forward"}


def test_without_any_rule_there_is_no_protection() -> None:
    assert ruleset_protection([]) is None
    assert "main has no branch protection" in settings_problems(_REPO, ruleset_protection([]))


def test_required_checks_and_blocked_force_pushes_satisfy_the_settings() -> None:
    protection = ruleset_protection([_STATUS_RULE, _NO_FORCE_RULE])
    assert settings_problems(_REPO, protection) == []


def test_a_ruleset_without_required_checks_is_reported() -> None:
    protection = ruleset_protection([_NO_FORCE_RULE])
    assert settings_problems(_REPO, protection) == ["main does not require CI"]


def test_a_ruleset_that_allows_force_pushes_is_reported() -> None:
    protection = ruleset_protection([_STATUS_RULE])
    assert settings_problems(_REPO, protection) == ["main allows force pushes"]


def test_status_rule_parameters_of_the_wrong_shape_count_as_no_checks() -> None:
    odd: dict[str, object] = {
        "type": "required_status_checks",
        "parameters": {"required_status_checks": "x"},
    }
    protection = ruleset_protection([odd, _NO_FORCE_RULE])
    assert settings_problems(_REPO, protection) == ["main does not require CI"]
