"""Thin, list-argument wrappers over the git CLI (read-only)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from publish_check_rules.model import PublishCheckError

__all__ = [
    "BlobRef",
    "Commit",
    "git_bytes",
    "git_text",
    "history_blobs",
    "history_paths",
    "list_commits",
    "read_blobs",
]

_GIT_TIMEOUT_S = 300
# Dependabot opens GitHub-owned branches with GitHub as committer; they are not the repository's own history.
_PUBLISHED_REFS = ("--exclude=refs/remotes/*/dependabot/*", "--all")


@dataclass(frozen=True)
class BlobRef:
    sha: str
    size_bytes: int
    path: str


@dataclass(frozen=True)
class Commit:
    sha: str
    author_name: str
    author_email: str
    committer_name: str
    committer_email: str
    subject: str
    body: str


def git_bytes(root: Path, args: list[str], stdin: bytes | None = None) -> bytes:
    """Run `git -C root args`; raise with stderr on failure."""
    try:
        done = subprocess.run(
            ["git", "-C", str(root), *args],
            input=stdin,
            capture_output=True,
            check=False,
            timeout=_GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PublishCheckError(f"git {' '.join(args[:2])} could not run: {exc}") from exc
    if done.returncode != 0:
        err = done.stderr.decode("utf-8", "replace").strip()
        raise PublishCheckError(f"git {' '.join(args[:2])} failed ({done.returncode}): {err}")
    return done.stdout


def git_text(root: Path, args: list[str]) -> str:
    return git_bytes(root, args).decode("utf-8", "replace")


def history_blobs(root: Path) -> list[BlobRef]:
    """Every blob reachable from any ref but Dependabot's branches, with one path each (rev-list + cat-file)."""
    listing = git_bytes(root, ["rev-list", "--objects", *_PUBLISHED_REFS])
    fmt = "--batch-check=%(objecttype) %(objectname) %(objectsize) %(rest)"
    checked = git_bytes(root, ["cat-file", fmt], stdin=listing)
    blobs: list[BlobRef] = []
    for line in checked.decode("utf-8", "replace").splitlines():
        parts = line.split(" ", 3)
        if len(parts) < 3 or parts[0] != "blob":
            continue
        path = parts[3] if len(parts) == 4 else ""
        blobs.append(BlobRef(sha=parts[1], size_bytes=int(parts[2]), path=path))
    return blobs


def read_blobs(root: Path, shas: list[str]) -> dict[str, bytes]:
    """Read blob contents through one `cat-file --batch` stream."""
    if not shas:
        return {}
    raw = git_bytes(root, ["cat-file", "--batch"], stdin=("\n".join(shas) + "\n").encode())
    out: dict[str, bytes] = {}
    pos = 0
    while pos < len(raw):
        end = raw.index(b"\n", pos)
        header = raw[pos:end].decode().split()
        if len(header) != 3:
            raise PublishCheckError(f"cat-file --batch: unexpected header {header!r}")
        size = int(header[2])
        out[header[0]] = raw[end + 1 : end + 1 + size]
        pos = end + 1 + size + 1
    return out


def list_commits(root: Path) -> list[Commit]:
    """All commits on every ref except Dependabot's branches."""
    fmt = "%x1e%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%s%x1f%b"
    raw = git_text(root, ["log", *_PUBLISHED_REFS, f"--format={fmt}"])
    commits: list[Commit] = []
    for record in raw.split("\x1e")[1:]:
        fields = record.split("\x1f")
        if len(fields) != 7:
            raise PublishCheckError(f"git log record has {len(fields)} fields, expected 7")
        commits.append(Commit(*fields))
    return commits


def history_paths(root: Path) -> dict[str, str]:
    """Every path ever touched on any ref, mapped to the first commit (short id) that did."""
    # quotepath off: a non-ASCII path would otherwise come back quoted and escaped, hiding it from
    # the anchored denylist regexes
    raw = git_text(
        root,
        [
            "-c",
            "core.quotepath=false",
            "log",
            *_PUBLISHED_REFS,
            "--no-renames",
            "--name-only",
            "--format=%x1e%h",
        ],
    )
    seen: dict[str, str] = {}
    for record in raw.split("\x1e")[1:]:
        sha, *paths = record.split("\n")
        for path in paths:
            if path.strip():
                seen.setdefault(path, sha.strip())
    return seen
