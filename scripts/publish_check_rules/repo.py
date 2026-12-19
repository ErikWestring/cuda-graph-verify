"""Repository front door: community files, licence, version, citation and package metadata agree."""

from __future__ import annotations

import re
import tomllib

from publish_check_rules import policy
from publish_check_rules.context import Context
from publish_check_rules.engine import glob_any
from publish_check_rules.model import Check, Hit, Scan

__all__ = ["checks", "citation_fields", "license_kind"]

_CFF_KEY = re.compile(r"^([A-Za-z][\w-]*):\s*(.*?)\s*$")
_VERSION_ASSIGN = re.compile(r"^__version__\s*=\s*[\"']([^\"']+)[\"']", re.MULTILINE)
_CHANGELOG_VERSION = re.compile(r"^##\s+\[?v?(\d+\.\d+[^\]\s]*)\]?", re.MULTILINE)
_LICENSE_PLACEHOLDER = re.compile(
    r"[<\[](?:year|yyyy|name of copyright owner|fullname|owner)[>\]]", re.IGNORECASE
)


def _first(ctx: Context, names: tuple[str, ...]) -> str:
    return next((p for p in ctx.tracked if glob_any(p, names)), "")


def _pyproject(ctx: Context) -> dict[str, object]:
    text = ctx.text("pyproject.toml") if "pyproject.toml" in ctx.tracked else None
    if text is None:
        return {}
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        return {"__error__": str(exc)}


def _project(ctx: Context) -> dict[str, object]:
    table = _pyproject(ctx).get("project", {})
    return {str(k): v for k, v in table.items()} if isinstance(table, dict) else {}


def citation_fields(text: str) -> dict[str, str]:
    """Top-level CITATION.cff keys with their unquoted scalar value ('' for a block)."""
    found: dict[str, str] = {}
    for line in text.splitlines():
        match = _CFF_KEY.match(line)
        if match:
            found[match.group(1)] = match.group(2).strip("\"'")
    return found


def license_kind(text: str) -> str:
    """SPDX id whose signature phrases all occur in the licence text, else ''."""
    flat = " ".join(text.split())
    for spdx, phrases in policy.LICENSE_SIGNATURES:
        if all(p in flat for p in phrases):
            return spdx
    return ""


def scan_files(ctx: Context) -> Scan:
    """The files GitHub's community profile and a careful reader look for."""
    hits = [
        Hit(names[0], 0, "REPO-FILES", f"missing {label}")
        for label, names in policy.REQUIRED_FILES
        if not _first(ctx, names)
    ]
    return Scan(len(policy.REQUIRED_FILES), tuple(hits))


def _declared_licenses(ctx: Context) -> list[tuple[str, str]]:
    """(where, SPDX id) from pyproject, CITATION.cff and a README licence badge."""
    found: list[tuple[str, str]] = []
    declared = _project(ctx).get("license")
    if isinstance(declared, str):
        found.append(("pyproject.toml", declared))
    if "CITATION.cff" in ctx.tracked:
        value = citation_fields(ctx.text("CITATION.cff") or "").get("license", "")
        if value:
            found.append(("CITATION.cff", value))
    badge = (
        re.search(policy.LICENSE_BADGE, ctx.text("README.md") or "")
        if "README.md" in ctx.tracked
        else None
    )
    if badge:
        found.append(("README.md", badge.group(1).replace("--", "-")))
    return found


def scan_license(ctx: Context) -> Scan:
    """LICENSE text, pyproject, CITATION and the README badge name the same licence."""
    path = _first(ctx, policy.LICENSE_FILES)
    if not path:
        return Scan(0, note="no licence file")
    text = ctx.text(path) or ""
    kind = license_kind(text)
    hits: list[Hit] = []
    if not kind:
        hits.append(Hit(path, 1, "REPO-LICENSE", "licence text not recognised"))
    if _LICENSE_PLACEHOLDER.search(text):
        hits.append(Hit(path, 1, "REPO-LICENSE", "template placeholder left in the licence"))
    hits += [
        Hit(where, 0, "REPO-LICENSE", f"declares {spdx}, {path} is {kind}")
        for where, spdx in _declared_licenses(ctx)
        if kind and spdx != kind
    ]
    classifiers = _project(ctx).get("classifiers", [])
    if (
        isinstance(_project(ctx).get("license"), str)
        and isinstance(classifiers, list)
        and any(str(c).startswith("License ::") for c in classifiers)
    ):
        hits.append(
            Hit(
                "pyproject.toml",
                0,
                "REPO-LICENSE",
                "License classifier next to an SPDX license expression (PEP 639)",
            )
        )
    return Scan(1, tuple(hits))


def _versions(ctx: Context) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    version = _project(ctx).get("version")
    if isinstance(version, str):
        found.append(("pyproject.toml", version))
    if "CITATION.cff" in ctx.tracked:
        cff = citation_fields(ctx.text("CITATION.cff") or "").get("version", "")
        if cff:
            found.append(("CITATION.cff", cff))
    for path in (p for p in ctx.tracked if glob_any(p, policy.VERSION_SOURCES)):
        match = _VERSION_ASSIGN.search(ctx.text(path) or "")
        if match:
            found.append((path, match.group(1)))
    if "CHANGELOG.md" in ctx.tracked:
        match = _CHANGELOG_VERSION.search(ctx.text("CHANGELOG.md") or "")
        if match:
            found.append(("CHANGELOG.md", match.group(1)))
    return found


def scan_version(ctx: Context) -> Scan:
    """pyproject, CITATION.cff, `__version__` and the newest changelog entry agree."""
    found = _versions(ctx)
    if not found:
        return Scan(0, note="no version declared")
    reference_path, reference = found[0]
    hits = [
        Hit(path, 0, "REPO-VERSION", f"version {value}, {reference_path} says {reference}")
        for path, value in found[1:]
        if value != reference
    ]
    return Scan(len(found), tuple(hits))


def scan_citation(ctx: Context) -> Scan:
    if "CITATION.cff" not in ctx.tracked:
        return Scan(0, note="no CITATION.cff")
    fields = citation_fields(ctx.text("CITATION.cff") or "")
    hits = [
        Hit("CITATION.cff", 0, "REPO-CITATION", f"missing key: {key}")
        for key in policy.CITATION_KEYS
        if key not in fields
    ]
    return Scan(1, tuple(hits))


def _meta_problems(project: dict[str, object]) -> list[str]:
    problems = [
        f"[project] has no {key}"
        for key in policy.PROJECT_KEYS
        if key not in project and key not in _strs(project.get("dynamic"))
    ]
    description = project.get("description")
    if isinstance(description, str) and len(description) < policy.DESCRIPTION_MIN_CHARS:
        problems.append(f"description shorter than {policy.DESCRIPTION_MIN_CHARS} characters")
    urls = project.get("urls")
    labels = {str(k).lower() for k in urls} if isinstance(urls, dict) else set()
    if not labels & set(policy.PROJECT_URL_LABELS):
        problems.append("[project.urls] has no " + " / ".join(policy.PROJECT_URL_LABELS))
    return problems


def _strs(node: object) -> list[str]:
    return [str(x) for x in node] if isinstance(node, list) else []


def scan_metadata(ctx: Context) -> Scan:
    """Package metadata a PyPI or GitHub visitor sees: description, licence, links, keywords."""
    data = _pyproject(ctx)
    if not data:
        return Scan(0, note="no pyproject.toml")
    if "__error__" in data:
        return Scan(
            1, (Hit("pyproject.toml", 0, "REPO-METADATA", f"invalid TOML: {data['__error__']}"),)
        )
    hits = [Hit("pyproject.toml", 0, "REPO-METADATA", p) for p in _meta_problems(_project(ctx))]
    return Scan(1, tuple(hits))


def checks() -> tuple[Check, ...]:
    return (
        Check("REPO-FILES", "repo", "README, licence and community files present", scan_files),
        Check("REPO-LICENSE", "repo", "one licence, named the same everywhere", scan_license),
        Check("REPO-VERSION", "repo", "one version across metadata files", scan_version),
        Check("REPO-CITATION", "repo", "CITATION.cff has the required keys", scan_citation),
        Check("REPO-METADATA", "repo", "pyproject metadata complete", scan_metadata),
    )
