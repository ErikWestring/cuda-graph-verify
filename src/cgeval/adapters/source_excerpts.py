"""Verbatim source excerpts: the manifest, the marker lines and the source reader.

The low-level code comes from the reference trainer with identical code lines, never rewritten
(the excerpt rule). An excerpt is lines ``first``-``last`` of one source file at
the pinned commit, pasted between a begin and an end marker into a ``_src_*.py`` module. Comments
and docstrings that carried local tracker ids were scrubbed for the public release, so the
``source_excerpts.toml`` manifest records each excerpt with the sha256 of its code lines, taken
without comments, docstrings and blank lines.
"""

import ast
import hashlib
import io
import subprocess
import tokenize
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Self

import tomli_w
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from cgeval.core.errors import ExcerptError

__all__ = [
    "END_MARKER",
    "MANIFEST_NAME",
    "Excerpt",
    "ExcerptRange",
    "Manifest",
    "load_manifest",
    "paste_excerpt",
    "read_region",
    "sha256_code_lines",
    "source_lines",
]

MANIFEST_NAME = "source_excerpts.toml"
END_MARKER = "# <<< source\n"
_TARGET_PATTERN = r"^src/cgeval/([a-z_]+/)*_src_[a-z0-9_]+\.py$"
_SOURCE_PATTERN = r"^[A-Za-z0-9_][A-Za-z0-9_./-]*\.py$"


class ExcerptRange(BaseModel):
    """Which source lines go into which excerpt module."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target: str = Field(pattern=_TARGET_PATTERN)
    source: str = Field(pattern=_SOURCE_PATTERN)
    first: int = Field(ge=1)
    last: int = Field(ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.last < self.first or ".." in Path(self.source).parts:
            raise ValueError(f"bad range {self.source}:{self.first}-{self.last}")
        return self

    def begin_marker(self, commit: str) -> str:
        """Return the marker line that opens this excerpt in its target module."""
        return f"# >>> source {self.source}:{self.first}-{self.last} @{commit[:8]}\n"


class Excerpt(ExcerptRange):
    """A pasted excerpt and the sha256 of its lines."""

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Manifest(BaseModel):
    """Every excerpt, all from one pinned source commit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    excerpt: tuple[Excerpt, ...] = ()


def sha256_code_lines(lines: Sequence[str]) -> str:
    """Return the sha256 of the code lines, without comments, docstrings and blank lines.

    The same function hashes the pasted region and the pinned source lines, so only a code change
    moves the hash; a comment or docstring change (such as scrubbing a tracker id) does not.

    Raises:
        ExcerptError: if the lines do not tokenize or parse as Python.
    """
    kept = list(lines)
    try:
        for token in tokenize.generate_tokens(io.StringIO("".join(lines)).readline):
            if token.type == tokenize.COMMENT:
                row, col = token.start[0] - 1, token.start[1]
                kept[row] = kept[row][:col]
    except (tokenize.TokenError, IndentationError) as exc:
        raise ExcerptError(f"excerpt lines do not tokenize: {exc}") from exc
    stripped = "".join(f"{line.rstrip()}\n" for line in kept)
    docstring_rows = _docstring_rows(stripped)
    code = "".join(
        f"{line.rstrip()}\n"
        for row, line in enumerate(kept, start=1)
        if line.strip() and row not in docstring_rows
    )
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _docstring_rows(code: str) -> set[int]:
    """The 1-based rows of every module, class and function docstring in ``code``."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ExcerptError(f"excerpt lines do not parse: {exc}") from exc
    rows: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        first = node.body[0] if node.body else None
        is_text = (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        )
        if is_text and first is not None and first.end_lineno is not None:
            rows.update(range(first.lineno, first.end_lineno + 1))
    return rows


def load_manifest(path: Path) -> Manifest:
    """Read and validate the manifest.

    Raises:
        ExcerptError: if the file is missing, is not TOML or does not match the schema.
    """
    try:
        return Manifest.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except (OSError, tomllib.TOMLDecodeError, ValidationError) as exc:
        raise ExcerptError(f"{path}: {exc}") from exc


def source_lines(source_repo: Path, commit: str, source: str) -> list[str]:
    """Return the lines of ``source`` at ``commit``, read with ``git show``, endings kept.

    Raises:
        ExcerptError: if git cannot show the file.
    """
    done = subprocess.run(
        ["git", "-C", str(source_repo), "show", f"{commit}:{source}"],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    if done.returncode != 0:
        raise ExcerptError(f"git show {commit[:8]}:{source} failed: {done.stderr.strip()}")
    return done.stdout.splitlines(keepends=True)


def read_region(module_lines: Sequence[str], begin: str) -> list[str]:
    """Return the lines between ``begin`` and the next end marker.

    Raises:
        ExcerptError: if ``begin`` is not there exactly once or the region has no end marker.
    """
    starts = [i for i, line in enumerate(module_lines) if line == begin]
    if len(starts) != 1:
        raise ExcerptError(f"begin marker {begin.strip()!r} found {len(starts)} times")
    start = starts[0] + 1
    for end in range(start, len(module_lines)):
        if module_lines[end] == END_MARKER:
            return list(module_lines[start:end])
    raise ExcerptError(f"no end marker after {begin.strip()!r}")


def paste_excerpt(source_repo: Path, repo_root: Path, wanted: ExcerptRange) -> Excerpt:
    """Append source lines ``first``-``last`` to the target module and record them.

    Raises:
        ExcerptError: if the range is past the end of the source file, the source does not end
            its last line, or the manifest is invalid.
    """
    manifest_path = repo_root / MANIFEST_NAME
    manifest = load_manifest(manifest_path)
    lines = source_lines(source_repo, manifest.commit, wanted.source)
    if wanted.last > len(lines):
        raise ExcerptError(f"{wanted.source} has {len(lines)} lines, asked for {wanted.last}")
    region = lines[wanted.first - 1 : wanted.last]
    if not region[-1].endswith("\n"):
        raise ExcerptError(f"{wanted.source}:{wanted.last} has no line ending")
    excerpt = Excerpt(**wanted.model_dump(), sha256=sha256_code_lines(region))
    target = repo_root / wanted.target
    with target.open("a", encoding="utf-8") as out:
        out.write("\n" + wanted.begin_marker(manifest.commit) + "".join(region) + END_MARKER)
    updated = manifest.model_copy(update={"excerpt": (*manifest.excerpt, excerpt)})
    manifest_path.write_text(tomli_w.dumps(updated.model_dump(mode="json")), encoding="utf-8")
    return excerpt
