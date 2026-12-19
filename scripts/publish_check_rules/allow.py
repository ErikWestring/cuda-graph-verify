"""Per-rule, per-file allowlist with mandatory reasons; stale entries are errors."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

from publish_check_rules.model import PublishCheckError

__all__ = ["Allow", "AllowEntry", "load_allow"]


@dataclass
class AllowEntry:
    rule: str
    file: str
    reason: str
    used: bool = False


@dataclass
class Allow:
    entries: list[AllowEntry] = field(default_factory=list)
    retired_terms: tuple[str, ...] = ()
    suppression_baseline: dict[str, int] = field(default_factory=dict)
    source: str = "scripts/publish_check_allow.toml"

    def permits(self, rule: str, path: str) -> bool:
        """True when an entry covers (rule, path); marks the entry as used."""
        hit = False
        for entry in self.entries:
            if entry.rule == rule and fnmatchcase(path, entry.file):
                entry.used = True
                hit = True
        return hit

    def unused(self, rules_run: set[str]) -> list[AllowEntry]:
        return [e for e in self.entries if e.rule in rules_run and not e.used]

    def unknown_rules(self, known: set[str]) -> list[AllowEntry]:
        return [e for e in self.entries if e.rule not in known]


def _text(raw: dict[str, object], key: str, index: int) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise PublishCheckError(f"allowlist entry #{index}: '{key}' must be a non-empty string")
    return value


def _entry(raw: dict[str, object], index: int) -> AllowEntry:
    return AllowEntry(
        rule=_text(raw, "rule", index),
        file=_text(raw, "file", index),
        reason=_text(raw, "reason", index),
    )


def load_allow(path: Path) -> Allow:
    """Read the allowlist; a missing file means an empty one."""
    if not path.is_file():
        return Allow(source=path.name)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise PublishCheckError(f"{path}: invalid TOML: {exc}") from exc
    raw_entries = data.get("allow", [])
    if not isinstance(raw_entries, list):
        raise PublishCheckError(f"{path}: 'allow' must be an array of tables")
    entries = [_entry(raw, i) for i, raw in enumerate(raw_entries, 1)]
    terms = data.get("retired", {}).get("terms", [])
    if not isinstance(terms, list) or not all(isinstance(t, str) for t in terms):
        raise PublishCheckError(f"{path}: [retired] terms must be a list of strings")
    baseline = data.get("suppressions", {})
    if not isinstance(baseline, dict) or not all(isinstance(v, int) for v in baseline.values()):
        raise PublishCheckError(f"{path}: [suppressions] must map file paths to integer counts")
    return Allow(
        entries=entries,
        retired_terms=tuple(terms),
        suppression_baseline=dict(baseline),
        source=path.name,
    )
