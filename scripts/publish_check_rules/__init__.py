"""Rule modules for the publication gate; `all_checks` is the single registry."""

from __future__ import annotations

from publish_check_rules import (
    commits,
    config,
    external,
    history,
    hygiene,
    licences,
    markdown,
    package,
    prose,
    quality,
    readme,
    repo,
    results,
    settings,
    text,
    tree,
)
from publish_check_rules.model import Check, PublishCheckError

__all__ = ["GROUPS", "all_checks"]

GROUPS = ("tree", "format", "docs", "code", "repo", "history", "commits", "results", "config")


def all_checks() -> tuple[Check, ...]:
    """Every check, with rule ids verified to be unique and groups known."""
    found = (
        *tree.checks(),
        *hygiene.checks(),
        *text.checks(),
        *prose.checks(),
        *markdown.checks(),
        *licences.checks(),
        *package.checks(),
        *settings.checks(),
        *quality.checks(),
        *repo.checks(),
        *readme.checks(),
        *history.checks(),
        *external.checks(),
        *commits.checks(),
        *results.checks(),
        *config.checks(),
    )
    seen: set[str] = set()
    for check in found:
        if check.rule in seen:
            raise PublishCheckError(f"duplicate rule id {check.rule}")
        if check.group not in GROUPS:
            raise PublishCheckError(f"{check.rule}: unknown group {check.group}")
        seen.add(check.rule)
    return found
