"""Markdown structure rules: anchors, headings, image alt text, fence languages, orphans, typos."""

from __future__ import annotations

import re
from collections.abc import Callable
from itertools import pairwise
from posixpath import dirname, join

from publish_check_rules import patterns as pat
from publish_check_rules import policy
from publish_check_rules.context import Context
from publish_check_rules.engine import glob_any
from publish_check_rules.mdparse import (
    anchors,
    fences,
    headings,
    link_targets,
    prose_lines,
    resolve,
)
from publish_check_rules.model import Check, Hit, Scan

__all__ = ["checks"]

_EXTERNAL = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|//)", re.IGNORECASE)
_EMPTY_ALT = re.compile(r"!\[\s*\]\(")
_IMG_TAG = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_HAS_ALT = re.compile(r"\balt\s*=\s*\"[^\"]+\"", re.IGNORECASE)
_CODE_SPAN = re.compile(r"`[^`]*`")
_REPEATED = re.compile(pat.REPEATED_WORD)

_PerFile = Callable[[str, str], list[tuple[int, str]]]


def _markdown(ctx: Context) -> list[str]:
    return [p for p in ctx.tracked if p.endswith(".md") and not glob_any(p, policy.SELF_EXEMPT)]


def _per_file(ctx: Context, rule: str, finder: _PerFile) -> Scan:
    hits: list[Hit] = []
    paths = _markdown(ctx)
    for path in paths:
        text = ctx.text(path)
        if text is not None:
            hits.extend(Hit(path, line, rule, msg) for line, msg in finder(path, text))
    return Scan(len(paths), tuple(hits))


def scan_anchors(ctx: Context) -> Scan:
    """`#fragment` links into markdown files must name a heading that exists."""
    cache: dict[str, set[str]] = {}

    def known(path: str) -> set[str]:
        if path not in cache:
            text = ctx.text(path)
            cache[path] = {a.lower() for a in anchors(text)} if text is not None else set()
        return cache[path]

    def finder(path: str, text: str) -> list[tuple[int, str]]:
        out: list[tuple[int, str]] = []
        for number, target in link_targets(text):
            if "#" not in target or _EXTERNAL.match(target):
                continue
            fragment = target.split("#", 1)[1]
            dest = resolve(path, target) or path
            if dest.endswith(".md") and dest in ctx.tracked and fragment.lower() not in known(dest):
                out.append((number, f"no heading for anchor: {target}"))
        return out

    return _per_file(ctx, "DOCS-ANCHORS", finder)


def _alt_missing(_: str, text: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for number, line in prose_lines(text):
        if _EMPTY_ALT.search(line):
            out.append((number, "image without alt text"))
        out.extend(
            (number, "<img> without alt text")
            for tag in _IMG_TAG.findall(line)
            if not _HAS_ALT.search(tag)
        )
    return out


def _heading_issues(path: str, text: str) -> list[tuple[int, str]]:
    found = headings(text)
    if not found or glob_any(path, policy.HEADING_EXEMPT):
        return []
    out: list[tuple[int, str]] = []
    titles = [h for h in found if h.level == 1]
    if not titles:
        out.append((found[0].line, "no level-1 title"))
    out.extend((h.line, f"second level-1 title: {h.title[:40]}") for h in titles[1:])
    out.extend(
        (cur.line, f"heading jumps from level {prev.level} to {cur.level}")
        for prev, cur in pairwise(found)
        if cur.level > prev.level + 1
    )
    return out


def _fence_language(_: str, text: str) -> list[tuple[int, str]]:
    return [(f.line, "code fence without a language") for f in fences(text) if not f.info]


def _repeated(_: str, text: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for number, line in prose_lines(text):
        for match in _REPEATED.finditer(_CODE_SPAN.sub("`", line)):
            if match.group(1).lower() not in pat.DOC_REPEATED_OK:
                out.append((number, f"repeated word: {match.group(0)}"))
    return out


def _link_graph_reach(ctx: Context, start: str) -> set[str]:
    """Markdown files reachable by relative links from `start`; a folder link opens its README."""
    tracked = set(ctx.tracked)
    listing: dict[str, list[str]] = {}
    for path in tracked:
        listing.setdefault(dirname(path), []).append(path)
    seen: set[str] = set()
    todo = [start]
    while todo:
        path = todo.pop()
        text = ctx.text(path) if path in tracked and path not in seen else None
        if text is None:
            continue
        seen.add(path)
        for _, target in link_targets(text):
            dest = "" if _EXTERNAL.match(target) else resolve(path, target)
            index = join(dest, "README.md")
            todo.extend([index] if index in tracked else [dest, *listing.get(dest, [])])
    return seen


def scan_orphans(ctx: Context) -> Scan:
    """Docs no reader can reach by following links from the README."""
    if "README.md" not in ctx.tracked:
        return Scan(0, note="no README.md")
    reached = _link_graph_reach(ctx, "README.md")
    scoped = [p for p in _markdown(ctx) if glob_any(p, policy.ORPHAN_SCOPE)]
    hits = [
        Hit(p, 0, "DOCS-ORPHAN", "not linked from the README or any page it links to")
        for p in scoped
        if p not in reached
    ]
    return Scan(len(scoped), tuple(hits))


def checks() -> tuple[Check, ...]:
    def per_file(rule: str, finder: _PerFile) -> Callable[[Context], Scan]:
        return lambda ctx: _per_file(ctx, rule, finder)

    return (
        Check("DOCS-ANCHORS", "docs", "links to headings that do not exist", scan_anchors),
        Check(
            "DOCS-IMAGE-ALT",
            "docs",
            "images without alt text",
            per_file("DOCS-IMAGE-ALT", _alt_missing),
        ),
        Check(
            "DOCS-HEADINGS",
            "docs",
            "one title, no skipped heading levels",
            per_file("DOCS-HEADINGS", _heading_issues),
        ),
        Check(
            "DOCS-FENCE-LANG",
            "docs",
            "code fences name a language",
            per_file("DOCS-FENCE-LANG", _fence_language),
        ),
        Check(
            "DOCS-REPEATED-WORD", "docs", "doubled words", per_file("DOCS-REPEATED-WORD", _repeated)
        ),
        Check("DOCS-ORPHAN", "docs", "docs unreachable from the README", scan_orphans),
    )
