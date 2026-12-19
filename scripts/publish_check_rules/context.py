"""Lazy, cached view of the repository that every check reads from."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from publish_check_rules import gitio
from publish_check_rules.allow import Allow
from publish_check_rules.model import PublishCheckError

__all__ = ["Context", "Identity"]

_BINARY_SNIFF_BYTES = 8000
_NOREPLY_LOGIN = re.compile(r"^(?:\d+\+)?([^@]+)@users\.noreply\.github\.com$")
_REMOTE_LOGIN = re.compile(r"github\.com[:/]([^/\s]+)/")
_MIN_NAME_PART_LEN = 3
_HISTORY_TEXT_MAX_BYTES = 1_000_000
_SHORT_SHA_LEN = 8


@dataclass(frozen=True)
class Identity:
    name: str
    parts: tuple[str, ...]
    login: str


_UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")


def decode_text(data: bytes) -> str | None:
    """File bytes as text, or None for binary.

    UTF-16 (a PowerShell redirect, a Windows export) is full of NUL bytes, so the NUL sniff alone
    would call it binary and every text rule would skip it; a BOM marks it as text."""
    if data.startswith(_UTF16_BOMS):
        return data.decode("utf-16", "replace")
    if b"\0" in data[:_BINARY_SNIFF_BYTES]:
        return None
    return data.decode("utf-8", "replace")


def _git_config(root: Path, key: str) -> str:
    try:
        return gitio.git_text(root, ["config", "--get", key]).strip()
    except PublishCheckError:
        return ""


def _head_author(root: Path) -> str:
    """The HEAD commit's author: a CI runner has no user.name, but the history it checks has one."""
    try:
        return gitio.git_text(root, ["log", "-1", "--format=%an"]).strip()
    except PublishCheckError:
        return ""


def _login(root: Path) -> str:
    match = _NOREPLY_LOGIN.match(_git_config(root, "user.email"))
    if match:
        return match.group(1)
    configured = _git_config(root, "github.user")
    if configured:
        return configured
    remote = _REMOTE_LOGIN.search(_git_config(root, "remote.origin.url"))
    return remote.group(1) if remote else ""


class Context:
    """Repository root plus lazily computed git facts."""

    def __init__(self, root: Path, allow: Allow, *, external: bool = True) -> None:
        self.root = root
        self.allow = allow
        self.external = external
        self._texts: dict[str, str | None] = {}

    @cached_property
    def identity(self) -> Identity:
        name = _git_config(self.root, "user.name") or _head_author(self.root)
        if not name:
            raise PublishCheckError(
                "git config user.name is empty and HEAD has no author: cannot derive the name rules"
            )
        parts = tuple(p for p in re.split(r"\s+", name) if len(p) >= _MIN_NAME_PART_LEN)
        return Identity(name=name, parts=parts, login=_login(self.root))

    @cached_property
    def tracked(self) -> list[str]:
        """Tracked plus untracked-but-not-ignored paths that exist on disk, sorted."""
        raw = gitio.git_bytes(
            self.root, ["ls-files", "-z", "--cached", "--others", "--exclude-standard"]
        )
        paths = {p.decode("utf-8", "replace") for p in raw.split(b"\0") if p}
        return sorted(p for p in paths if (self.root / p).is_file())

    @cached_property
    def index_modes(self) -> dict[str, str]:
        """Git file mode (100644, 100755, 120000, ...) per tracked path, including symlinks."""
        raw = gitio.git_bytes(self.root, ["ls-files", "-z", "--stage"])
        modes: dict[str, str] = {}
        for entry in (e for e in raw.split(b"\0") if e):
            meta, path = entry.split(b"\t", 1)
            modes[path.decode("utf-8", "replace")] = meta.split(b" ", 1)[0].decode("ascii")
        return modes

    @cached_property
    def untracked(self) -> list[str]:
        raw = gitio.git_bytes(self.root, ["ls-files", "-z", "--others", "--exclude-standard"])
        return sorted(p.decode("utf-8", "replace") for p in raw.split(b"\0") if p)

    def text(self, path: str) -> str | None:
        """File text, or None for a binary file."""
        if path not in self._texts:
            data = (self.root / path).read_bytes()
            self._texts[path] = decode_text(data)
        return self._texts[path]

    @cached_property
    def blobs(self) -> list[gitio.BlobRef]:
        return gitio.history_blobs(self.root)

    @cached_property
    def history_texts(self) -> list[tuple[str, str, str]]:
        """(path, short blob id, text) for every text blob in history up to 1 MB."""
        small = [b for b in self.blobs if b.size_bytes <= _HISTORY_TEXT_MAX_BYTES]
        contents = gitio.read_blobs(self.root, [b.sha for b in small])
        out: list[tuple[str, str, str]] = []
        for blob in small:
            text = decode_text(contents[blob.sha])
            if text is not None:
                out.append((blob.path, blob.sha[:_SHORT_SHA_LEN], text))
        return out

    @cached_property
    def commits(self) -> list[gitio.Commit]:
        return gitio.list_commits(self.root)

    @cached_property
    def history_paths(self) -> dict[str, str]:
        return gitio.history_paths(self.root)

    @cached_property
    def refs(self) -> list[str]:
        out = gitio.git_text(self.root, ["for-each-ref", "--format=%(refname)"])
        return [line for line in out.splitlines() if line]
