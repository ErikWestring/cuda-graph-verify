"""Markdown helpers: fence-aware lines, headings, GitHub anchor slugs and link targets."""

from __future__ import annotations

import re
from dataclasses import dataclass
from posixpath import dirname, join, normpath

__all__ = [
    "Fence",
    "Heading",
    "anchors",
    "fences",
    "headings",
    "link_targets",
    "prose_lines",
    "resolve",
    "slug",
]

_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})\s*([^`\s]*)")
_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_FRONT_MATTER = "---"
_CODE_SPAN = re.compile(r"`[^`]*`")
_LINK = re.compile(r"!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_LINK_DEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*<?(\S+?)>?(?:\s|$)")
_INLINE_LINK_TEXT = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_HTML_ID = re.compile(r"<a\s+(?:name|id)=\"([^\"]+)\"", re.IGNORECASE)
_SLUG_DROP = re.compile(r"[^\w\- ]")


@dataclass(frozen=True)
class Heading:
    line: int
    level: int
    title: str


@dataclass(frozen=True)
class Fence:
    line: int
    info: str


def _scan(text: str) -> tuple[list[tuple[int, str]], list[Fence]]:
    """Lines outside fenced code and front matter, plus every opening fence."""
    lines = text.splitlines()
    start = 0
    if lines and lines[0].strip() == _FRONT_MATTER:
        closing = [i for i, line in enumerate(lines[1:], 1) if line.strip() == _FRONT_MATTER]
        start = closing[0] + 1 if closing else 0
    prose: list[tuple[int, str]] = []
    openings: list[Fence] = []
    marker = ""
    for number, line in enumerate(lines[start:], start + 1):
        found = _FENCE.match(line)
        if found and not marker:
            marker = found.group(1)
            openings.append(Fence(number, found.group(2)))
        elif found and found.group(1).startswith(marker) and not found.group(2):
            marker = ""
        elif not marker:
            prose.append((number, line))
    return prose, openings


def prose_lines(text: str) -> list[tuple[int, str]]:
    return _scan(text)[0]


def fences(text: str) -> list[Fence]:
    return _scan(text)[1]


def headings(text: str) -> list[Heading]:
    out: list[Heading] = []
    for number, line in prose_lines(text):
        found = _HEADING.match(line)
        if found:
            out.append(Heading(number, len(found.group(1)), found.group(2)))
    return out


def slug(title: str) -> str:
    """GitHub's heading anchor: link text kept, markup dropped, lowercased, spaces to dashes."""
    plain = _INLINE_LINK_TEXT.sub(r"\1", title).replace("`", "")
    return _SLUG_DROP.sub("", plain.strip().lower()).replace(" ", "-")


def anchors(text: str) -> set[str]:
    """Every anchor GitHub renders for the file, with -1, -2 suffixes on repeated headings."""
    seen: dict[str, int] = {}
    out: set[str] = set(_HTML_ID.findall(text))
    for heading in headings(text):
        base = slug(heading.title)
        count = seen.get(base, 0)
        out.add(base if count == 0 else f"{base}-{count}")
        seen[base] = count + 1
    return out


def link_targets(text: str) -> list[tuple[int, str]]:
    """(line, target) for inline links, images and reference definitions outside code."""
    found: list[tuple[int, str]] = []
    for number, line in prose_lines(text):
        found.extend((number, m.group(1)) for m in _LINK.finditer(_CODE_SPAN.sub("", line)))
        definition = _LINK_DEF.match(line)
        if definition:
            found.append((number, definition.group(1)))
    return found


def resolve(source: str, target: str) -> str:
    """Repo-relative path a relative link in `source` points at ('' for a same-file anchor)."""
    rel = target.split("#", 1)[0].split("?", 1)[0]
    if not rel:
        return ""
    return normpath(rel.lstrip("/") if rel.startswith("/") else join(dirname(source), rel))
