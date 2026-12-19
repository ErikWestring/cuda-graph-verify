"""Shared value types for the publication gate."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from publish_check_rules.context import Context

__all__ = ["Check", "Hit", "PublishCheckError", "Scan"]


class PublishCheckError(RuntimeError):
    """A tool, config or allowlist problem that stops the gate (not a rule hit)."""


@dataclass(frozen=True)
class Hit:
    """One finding. `ref` is a commit or blob id for history findings."""

    path: str
    line: int
    rule: str
    text: str
    ref: str = ""

    def render(self) -> str:
        where = f"{self.path}@{self.ref}" if self.ref else self.path
        return f"{where}:{self.line}: {self.rule}: {self.text}"


@dataclass(frozen=True)
class Scan:
    """What one check looked at and found."""

    files: int
    hits: tuple[Hit, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class Check:
    """A named rule: stable id, the group that runs it, one function."""

    rule: str
    group: str
    summary: str
    run: Callable[[Context], Scan]
    uses_identity: bool = False
