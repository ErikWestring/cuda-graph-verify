"""Documentation wording, code-comment hygiene and relative-link rules."""

from __future__ import annotations

import re

from publish_check_rules import patterns as pat
from publish_check_rules import policy
from publish_check_rules.context import Context
from publish_check_rules.engine import (
    LineRule,
    compile_all,
    compile_words,
    glob_any,
    match_lines,
    tree_check,
)
from publish_check_rules.mdparse import link_targets, resolve
from publish_check_rules.model import Check, Hit, Scan

__all__ = ["checks"]

_EXTERNAL = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|#|//)", re.IGNORECASE)
_SUPPRESSION = re.compile(pat.SUPPRESSION)
_LOCK = ("uv.lock",)


def _doc(
    rule: str, summary: str, regexes: tuple[re.Pattern[str], ...], scope: tuple[str, ...]
) -> Check:
    return tree_check(LineRule(rule, summary, "docs", regexes, scope=scope, exclude=_LOCK))


def _code(rule: str, summary: str, regexes: tuple[re.Pattern[str], ...]) -> Check:
    return tree_check(
        LineRule(rule, summary, "code", regexes, scope=policy.CODE_SCOPE, exclude=_LOCK)
    )


def scan_links(ctx: Context) -> Scan:
    """Relative markdown links must point at a tracked file or directory."""
    known = set(ctx.tracked)
    dirs = {d for p in known for d in _parents(p)}
    hits: list[Hit] = []
    files = 0
    for path in (p for p in ctx.tracked if p.endswith(".md")):
        text = ctx.text(path)
        if text is None:
            continue
        files += 1
        for number, target in link_targets(text):
            if _EXTERNAL.match(target):
                continue
            resolved = resolve(path, target)
            if resolved and resolved not in known and resolved not in dirs:
                hits.append(Hit(path, number, "DOCS-LINKS", f"broken relative link: {target}"))
    return Scan(files, tuple(hits))


def _parents(path: str) -> list[str]:
    parts = path.split("/")[:-1]
    return ["/".join(parts[: i + 1]) for i in range(len(parts))]


def scan_suppressions(ctx: Context) -> Scan:
    """Inline lint/type suppressions per file must not exceed the recorded baseline."""
    hits: list[Hit] = []
    files = 0
    for path in ctx.tracked:
        if not path.endswith(".py") or not glob_any(path, ("src/*", "tests/*")):
            continue
        text = ctx.text(path)
        if text is None:
            continue
        files += 1
        found = match_lines(text, (_SUPPRESSION,))
        allowed = ctx.allow.suppression_baseline.get(path, 0)
        if len(found) > allowed:
            line, _ = found[0]
            hits.append(
                Hit(
                    path,
                    line,
                    "CODE-SUPPRESSION",
                    f"{len(found)} inline suppressions, baseline {allowed}",
                )
            )
    return Scan(files, tuple(hits))


def checks() -> tuple[Check, ...]:
    claim = compile_words(pat.RANKING)
    return (
        _doc("DOCS-STATUS", "status wording", compile_words(pat.DOC_STATUS), policy.DOC_SCOPE),
        _doc(
            "DOCS-RETRO",
            "retroactive wording",
            (*compile_words(pat.DOC_RETRO), *compile_all(pat.DOC_RETRO_ANCHORED, re.IGNORECASE)),
            policy.DOC_SCOPE,
        ),
        _doc("DOCS-DIARY", "diary wording", compile_words(pat.DOC_DIARY), policy.DOC_SCOPE),
        _doc("DOCS-PROCESS", "process wording", compile_words(pat.PROCESS), policy.DOC_SCOPE),
        _doc(
            "DOCS-PRD-IMPL",
            "implementation detail in a PRD",
            compile_all(pat.PRD_IMPL),
            policy.PRD_SCOPE,
        ),
        _doc(
            "DOCS-PLACEHOLDER-URL",
            "placeholder URL, name or filler text",
            compile_all(pat.PLACEHOLDERS, re.IGNORECASE),
            policy.DOC_SCOPE,
        ),
        _doc("DOCS-CLAIM-RANK", "ranking words", claim, policy.CLAIM_SCOPE),
        Check("DOCS-LINKS", "docs", "broken relative markdown links", scan_links),
        _code("CODE-PROCESS", "process wording in code", compile_words(pat.PROCESS)),
        _code("CODE-SPEC-ID", "spec id in code", compile_all(pat.SPEC_ID)),
        _code("CODE-TASK-ID", "task id in code", compile_all(pat.TASK_ID)),
        _code("CODE-TASK-TAG", "task tag in code", compile_all(pat.TASK_TAG)),
        _code("CODE-MARKER", "TODO-style marker in code", compile_all(pat.CODE_MARKER)),
        _code("CODE-DEBUGGER", "debugger call left in code", compile_all(pat.DEBUGGER)),
        Check("CODE-SUPPRESSION", "code", "inline suppressions above baseline", scan_suppressions),
    )
