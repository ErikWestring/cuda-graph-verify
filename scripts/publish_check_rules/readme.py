"""README first screen, badge targets, repository slugs and changelog entry headings."""

from __future__ import annotations

import re

from publish_check_rules import policy
from publish_check_rules.context import Context
from publish_check_rules.mdparse import headings, prose_lines
from publish_check_rules.model import Check, Hit, Scan

__all__ = ["checks", "pitch_line"]

_README = "README.md"
_CHANGELOG = "CHANGELOG.md"
_NOT_PROSE = re.compile(
    r"^\s*(?:#|!\[|\[!\[|<|\||>|[-*+] |\d+\. |\[[^\]]*\]\([^)]*\)\s*(?:[·|]|$))"
)
_WORKFLOW_BADGE = re.compile(r"github\.com/[^/\s]+/[^/\s]+/actions/workflows/([^/\s)]+)/badge\.svg")
_GITHUB_SLUG = re.compile(
    r"github\.com[:/]([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?(?=[/)\s\"'#]|$)"
)
_CHANGELOG_ENTRY = re.compile(policy.CHANGELOG_ENTRY)
_SECTION = re.compile(policy.README_START_SECTION, re.IGNORECASE)


def pitch_line(text: str) -> int:
    """Line of the first prose sentence of README length within the first screen, else 0."""
    for number, line in prose_lines(text):
        if number > policy.README_FRONT_LINES:
            return 0
        plain = line.strip()
        if len(plain) >= policy.PITCH_MIN_CHARS and not _NOT_PROSE.match(plain):
            return number
    return 0


def _readme_issues(text: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    first = next((n for n, line in enumerate(text.splitlines(), 1) if line.strip()), 0)
    found = headings(text)
    if not found or found[0].level != 1 or found[0].line != first:
        out.append((first, "first line is not a level-1 title"))
    if not pitch_line(text):
        out.append((1, f"no one-paragraph pitch in the first {policy.README_FRONT_LINES} lines"))
    if not any(_SECTION.search(h.title) for h in found):
        out.append((1, "no install, quickstart or usage section"))
    return out


def scan_readme(ctx: Context) -> Scan:
    """A title, a pitch on the first screen, and a way to get started."""
    if _README not in ctx.tracked:
        return Scan(0, note="no README.md")
    issues = _readme_issues(ctx.text(_README) or "")
    return Scan(1, tuple(Hit(_README, n, "REPO-README", msg) for n, msg in issues))


def _names(ctx: Context) -> set[str]:
    names = {ctx.root.name.lower()}
    match = (
        re.search(r"(?m)^name\s*=\s*\"([^\"]+)\"", ctx.text("pyproject.toml") or "")
        if ("pyproject.toml" in ctx.tracked)
        else None
    )
    if match:
        names.add(match.group(1).lower())
    return names


def scan_badges(ctx: Context) -> Scan:
    """CI badges point at workflows that exist; GitHub links name this repository."""
    paths = [p for p in (_README, "CITATION.cff", "pyproject.toml") if p in ctx.tracked]
    names = _names(ctx)
    hits: list[Hit] = []
    for path in paths:
        for number, line in enumerate((ctx.text(path) or "").splitlines(), 1):
            for workflow in _WORKFLOW_BADGE.findall(line):
                if f".github/workflows/{workflow}" not in ctx.tracked:
                    hits.append(
                        Hit(path, number, "REPO-BADGES", f"badge for missing workflow {workflow}")
                    )
            hits.extend(
                Hit(path, number, "REPO-BADGES", f"link to another repository: {owner}/{repo}")
                for owner, repo in _GITHUB_SLUG.findall(line)
                if repo.lower() not in names and owner.lower() not in policy.GITHUB_NON_REPO
            )
    return Scan(len(paths), tuple(hits))


def scan_changelog(ctx: Context) -> Scan:
    """Each release heading names a version, as Keep a Changelog does."""
    if _CHANGELOG not in ctx.tracked:
        return Scan(0, note="no CHANGELOG.md")
    found = [
        h for h in headings(ctx.text(_CHANGELOG) or "") if h.level == policy.CHANGELOG_ENTRY_LEVEL
    ]
    hits = [
        Hit(_CHANGELOG, h.line, "REPO-CHANGELOG", f"entry heading is not a version: {h.title[:40]}")
        for h in found
        if not _CHANGELOG_ENTRY.match(h.title)
    ]
    if not found:
        hits.append(Hit(_CHANGELOG, 1, "REPO-CHANGELOG", "no version entries"))
    return Scan(1, tuple(hits))


def checks() -> tuple[Check, ...]:
    return (
        Check(
            "REPO-README", "repo", "README title, pitch and getting-started section", scan_readme
        ),
        Check("REPO-BADGES", "repo", "badge targets and repository links", scan_badges),
        Check("REPO-CHANGELOG", "repo", "changelog entries are versions", scan_changelog),
    )
