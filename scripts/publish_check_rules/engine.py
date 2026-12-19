"""Line-rule engine: scan tracked files or every historical blob for regex matches."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import partial

from publish_check_rules import patterns, policy
from publish_check_rules.context import Context, Identity
from publish_check_rules.model import Check, Hit, Scan

__all__ = [
    "LineRule",
    "compile_all",
    "compile_words",
    "glob_any",
    "history_check",
    "match_lines",
    "tree_check",
]

_MAX_PER_FILE = 10
_WINDOW_CHARS = 30
_REDACT_KEEP = 4
_MIN_CHAR_CLASSES = 3


def glob_any(path: str, globs: Iterable[str]) -> bool:
    return any(fnmatchcase(path, g.replace("**", "*")) for g in globs)


def compile_all(regexes: Iterable[str], flags: int = 0) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(r, flags) for r in regexes)


def compile_words(words: Iterable[str], flags: int = re.IGNORECASE) -> tuple[re.Pattern[str], ...]:
    """Word-bounded phrase patterns; spaces in a phrase match any whitespace run."""
    return tuple(re.compile(r"\b" + w.replace(" ", r"\s+") + r"\b", flags) for w in words)


@dataclass(frozen=True)
class LineRule:
    rule: str
    summary: str
    group: str
    patterns: tuple[re.Pattern[str], ...] = ()
    scope: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    exempt_lines: tuple[tuple[str, re.Pattern[str]], ...] = ()
    accept: Callable[[str], bool] | None = None
    redact: bool = False
    uses_identity: bool = False
    skip_self: bool = True


def shannon_bits(token: str) -> float:
    counts = {c: token.count(c) for c in set(token)}
    return -sum(n / len(token) * math.log2(n / len(token)) for n in counts.values())


def looks_random(token: str) -> bool:
    """High-entropy, mixed-class, not path-like and not a plain hex digest."""
    if token.count("/") > patterns.ENTROPY_MAX_SLASHES or re.search(patterns.SLUG_WORDS, token):
        return False
    classes = sum(bool(re.search(r, token)) for r in ("[a-z]", "[A-Z]", "[0-9]"))
    return classes >= _MIN_CHAR_CLASSES and shannon_bits(token) >= patterns.ENTROPY_MIN_BITS


def identity_patterns(identity: Identity) -> tuple[re.Pattern[str], ...]:
    words = {identity.name, *identity.parts, identity.login} - {""}
    # escape each token, not the spaces: compile_words turns a literal space into a whitespace run
    phrases = (" ".join(re.escape(token) for token in w.split()) for w in sorted(words))
    return compile_words(phrases, re.IGNORECASE)


def _snippet(line: str, match: re.Match[str], redact: bool) -> str:
    start, end = match.span()
    shown = match.group(0)
    if redact:
        shown = shown[:_REDACT_KEEP] + "...[redacted]"
    return (
        line[max(0, start - _WINDOW_CHARS) : start] + shown + line[end : end + _WINDOW_CHARS]
    ).strip()


def match_lines(
    text: str,
    pats: Iterable[re.Pattern[str]],
    accept: Callable[[str], bool] | None = None,
    redact: bool = False,
    skip_line: re.Pattern[str] | None = None,
) -> list[tuple[int, str]]:
    """(line number, snippet) per match; capped per file with a trailing count."""
    found: list[tuple[int, str]] = []
    pats = tuple(pats)
    for number, line in enumerate(text.splitlines(), 1):
        if skip_line is not None and skip_line.search(line):
            continue
        for pat in pats:
            found.extend(
                (number, _snippet(line, m, redact))
                for m in pat.finditer(line)
                if accept is None or accept(m.group(0))
            )
    if len(found) > _MAX_PER_FILE:
        extra = len(found) - _MAX_PER_FILE
        found = [*found[:_MAX_PER_FILE], (found[-1][0], f"... {extra} more matches in this file")]
    return found


def _active(rule: LineRule, path: str) -> bool:
    if rule.skip_self and glob_any(path, policy.SELF_EXEMPT):
        return False
    if rule.scope and not glob_any(path, rule.scope):
        return False
    return not glob_any(path, rule.exclude)


def _rule_patterns(ctx: Context, rule: LineRule) -> tuple[re.Pattern[str], ...]:
    return identity_patterns(ctx.identity) if rule.uses_identity else rule.patterns


def _line_skip(rule: LineRule, path: str) -> re.Pattern[str] | None:
    for glob, regex in rule.exempt_lines:
        if glob_any(path, (glob,)):
            return regex
    return None


def scan_tree(ctx: Context, rule: LineRule) -> Scan:
    pats = _rule_patterns(ctx, rule)
    hits: list[Hit] = []
    files = 0
    for path in ctx.tracked:
        if not _active(rule, path):
            continue
        text = ctx.text(path)
        if text is None:
            continue
        files += 1
        for number, snippet in match_lines(
            text, pats, rule.accept, rule.redact, _line_skip(rule, path)
        ):
            hits.append(Hit(path, number, rule.rule, snippet))
    return Scan(files, tuple(hits))


def scan_history(ctx: Context, rule: LineRule) -> Scan:
    pats = _rule_patterns(ctx, rule)
    hits: list[Hit] = []
    files = 0
    for path, sha, text in ctx.history_texts:
        if not _active(rule, path):
            continue
        files += 1
        for number, snippet in match_lines(text, pats, rule.accept, rule.redact):
            hits.append(Hit(path, number, rule.rule, snippet, ref=sha))
    return Scan(files, tuple(hits))


def tree_check(rule: LineRule) -> Check:
    run = partial(scan_tree, rule=rule)
    return Check(rule.rule, rule.group, rule.summary, run, rule.uses_identity)


def history_check(rule: LineRule) -> Check:
    run = partial(scan_history, rule=rule)
    return Check(rule.rule, "history", rule.summary, run, rule.uses_identity)
