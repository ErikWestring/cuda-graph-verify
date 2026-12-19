"""Every model and corpus a shipped config downloads is named in the licence table."""

from __future__ import annotations

import tomllib

from publish_check_rules.context import Context
from publish_check_rules.model import Check, Hit, Scan

__all__ = ["checks", "repo_ids"]

LICENCE_DOC = "docs/licences.md"
_LOCAL_PREFIX = "local/"


def repo_ids(node: object) -> set[str]:
    """Every Hugging Face `repo_id` value in a parsed config, local stand-ins excluded."""
    if isinstance(node, dict):
        found = {v for k, v in node.items() if k == "repo_id" and isinstance(v, str)}
        return {r for r in found if not r.startswith(_LOCAL_PREFIX)}.union(
            *(repo_ids(v) for v in node.values())
        )
    if isinstance(node, list):
        return set().union(*(repo_ids(v) for v in node))
    return set()


def scan_licence_table(ctx: Context) -> Scan:
    configs = [p for p in ctx.tracked if p.startswith("configs/") and p.endswith(".toml")]
    if not configs:
        return Scan(0, note="no shipped configs")
    if LICENCE_DOC not in ctx.tracked:
        return Scan(len(configs), (Hit(LICENCE_DOC, 0, "LICENCE-MISSING", "no licence table"),))
    table = ctx.text(LICENCE_DOC) or ""
    hits = [
        Hit(path, 0, "LICENCE-UNLISTED", f"{repo} is not in {LICENCE_DOC}")
        for path in configs
        for repo in sorted(repo_ids(tomllib.loads(ctx.text(path) or "")))
        if f"`{repo}`" not in table
    ]
    return Scan(len(configs), tuple(hits))


def checks() -> tuple[Check, ...]:
    return (
        Check(
            "LICENCE-TABLE",
            "docs",
            "every model and corpus in configs/ is in the licence table",
            scan_licence_table,
        ),
    )
