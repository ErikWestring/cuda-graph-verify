"""Whole-tree text rules: identity, dates, paths, hosts, secrets, retired terms, binary strings."""

from __future__ import annotations

import re
from collections.abc import Callable

from publish_check_rules import patterns as pat
from publish_check_rules import policy
from publish_check_rules.context import Context
from publish_check_rules.engine import (
    LineRule,
    compile_all,
    compile_words,
    glob_any,
    identity_patterns,
    looks_random,
    match_lines,
    scan_tree,
    tree_check,
)
from publish_check_rules.model import Check, Hit, Scan

__all__ = ["TEXT_RULES", "checks"]

_LOCK_FILES = ("uv.lock",)
_HEADER = re.compile(policy.CHANGELOG_HEADER)
_BINARY_MAX_BYTES = 5_000_000
_PRINTABLE_RUN = re.compile(rb"[\x20-\x7e]{6,}")


def _not_noreply(address: str) -> bool:
    return not address.endswith(pat.NOREPLY_SUFFIX)


def _rule(
    rule: str,
    summary: str,
    regexes: tuple[str, ...],
    *,
    accept: Callable[[str], bool] | None = None,
    redact: bool = False,
    exempt_lines: tuple[tuple[str, re.Pattern[str]], ...] = (),
) -> LineRule:
    return LineRule(
        rule,
        summary,
        "tree",
        compile_all(regexes),
        exclude=_LOCK_FILES,
        exempt_lines=exempt_lines,
        accept=accept,
        redact=redact,
    )


_DATE_EXEMPT = (("CHANGELOG.md", _HEADER),)

TEXT_RULES: tuple[LineRule, ...] = (
    _rule(
        "TEXT-EMAIL", "email address other than the noreply form", (pat.EMAIL,), accept=_not_noreply
    ),
    LineRule(
        "TEXT-NAME",
        "author name, its parts or login",
        "tree",
        uses_identity=True,
        exclude=(*_LOCK_FILES, *policy.NAME_ALLOWED_FILES),
    ),
    _rule("TEXT-DATE-ISO", "ISO date", (pat.DATE_ISO,), exempt_lines=_DATE_EXEMPT),
    _rule("TEXT-DATE-MONTH", "month-name date", (pat.DATE_MONTH,), exempt_lines=_DATE_EXEMPT),
    _rule("TEXT-TIMESTAMP", "timestamp or epoch time", pat.TIMESTAMPS, exempt_lines=_DATE_EXEMPT),
    _rule("TEXT-PATH-HOME", "absolute home path", pat.HOME_UNIX),
    _rule("TEXT-PATH-WINDOWS", "absolute user path", pat.HOME_WINDOWS),
    _rule("TEXT-IP-PRIVATE", "private IP address", pat.PRIVATE_IP),
    _rule("TEXT-HOST-PRIVATE", "private host name", pat.PRIVATE_HOST),
    _rule("TEXT-GPU-UUID", "GPU UUID", (pat.GPU_UUID,)),
    _rule("TEXT-SECRET-PREFIX", "token with a known prefix", pat.SECRET_PREFIXES, redact=True),
    _rule("TEXT-SECRET-ASSIGN", "secret assigned a literal", pat.SECRET_ASSIGN, redact=True),
    _rule(
        "TEXT-SECRET-ENTROPY",
        "high-entropy string",
        (pat.ENTROPY_TOKEN,),
        accept=looks_random,
        redact=True,
    ),
)

HISTORY_SUFFIXES = (
    "EMAIL",
    "NAME",
    "PATH-HOME",
    "PATH-WINDOWS",
    "IP-PRIVATE",
    "HOST-PRIVATE",
    "GPU-UUID",
    "SECRET-PREFIX",
    "SECRET-ASSIGN",
    "SECRET-ENTROPY",
)


def scan_retired(ctx: Context) -> Scan:
    """Retired terms listed in the allowlist file's [retired] table, whole tree."""
    if not ctx.allow.retired_terms:
        return Scan(0, note="no [retired] terms configured")
    rule = LineRule(
        "TEXT-RETIRED",
        "retired term",
        "tree",
        patterns=compile_words(ctx.allow.retired_terms),
        exclude=_LOCK_FILES,
    )
    return scan_tree(ctx, rule)


def scan_binary_strings(ctx: Context) -> Scan:
    """Printable strings inside binary files (images, parquet) against identity, path and host rules."""
    pats = (
        *compile_all((pat.EMAIL, pat.GPU_UUID, *pat.HOME_UNIX, *pat.HOME_WINDOWS, *pat.PRIVATE_IP)),
        *identity_patterns(ctx.identity),
    )
    hits: list[Hit] = []
    files = 0
    for path in ctx.tracked:
        if ctx.text(path) is not None or glob_any(path, policy.SELF_EXEMPT):
            continue
        data = (ctx.root / path).read_bytes()[:_BINARY_MAX_BYTES]
        files += 1
        runs = "\n".join(m.decode("ascii") for m in _PRINTABLE_RUN.findall(data))
        hits.extend(
            Hit(path, 0, "TEXT-BINARY-STRINGS", snippet)
            for _, snippet in match_lines(runs, pats, _not_noreply_or_other)
        )
    return Scan(files, tuple(hits))


def _not_noreply_or_other(matched: str) -> bool:
    return "@" not in matched or _not_noreply(matched)


def checks() -> tuple[Check, ...]:
    return (
        *(tree_check(r) for r in TEXT_RULES),
        Check("TEXT-RETIRED", "tree", "retired term (D4)", scan_retired),
        Check(
            "TEXT-BINARY-STRINGS", "tree", "private strings in binary files", scan_binary_strings
        ),
    )
