"""File hygiene: line endings, whitespace, conflict markers, odd paths, modes and image metadata."""

from __future__ import annotations

import re
import struct
from collections.abc import Callable
from posixpath import basename

from publish_check_rules import policy
from publish_check_rules.context import Context
from publish_check_rules.engine import glob_any
from publish_check_rules.model import Check, Hit, Scan

__all__ = ["checks", "image_metadata"]

_TextRule = Callable[[str], list[int]]

_BOM = "\ufeff"
_CONFLICT = re.compile(r"^(?:<{7}|>{7})(?: |$)|^\|{7}(?: |$)")
_TRAILING = re.compile(r"[ \t]+$")
_TAB_INDENT = re.compile(r"^ *\t")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SOI = b"\xff\xd8"
_JPEG_EXIF = re.compile(rb"\xff\xe1..Exif\x00", re.DOTALL)
_PNG_HEAD = struct.Struct(">I4s")
_PNG_CHUNK_OVERHEAD = 12
_MODE_SYMLINK = "120000"
_MODE_EXEC = "100755"
_SHEBANG = b"#!"


def _lines_where(text: str, pattern: re.Pattern[str]) -> list[int]:
    return [n for n, line in enumerate(text.splitlines(), 1) if pattern.search(line)]


def _crlf(text: str) -> list[int]:
    return [n for n, line in enumerate(text.split("\n"), 1) if line.endswith("\r")]


def _bom(text: str) -> list[int]:
    return [1] if text.startswith(_BOM) else []


def _final_newline(text: str) -> list[int]:
    return [text.count("\n") + 1] if text and not text.endswith("\n") else []


_TEXT_RULES: tuple[tuple[str, str, _TextRule, tuple[str, ...]], ...] = (
    ("FMT-CONFLICT", "merge-conflict markers", lambda t: _lines_where(t, _CONFLICT), ()),
    ("FMT-CRLF", "CRLF line endings", _crlf, policy.CRLF_OK),
    ("FMT-BOM", "UTF-8 byte-order mark", _bom, ()),
    ("FMT-TRAILING-WS", "trailing whitespace", lambda t: _lines_where(t, _TRAILING), ()),
    ("FMT-FINAL-NEWLINE", "no newline at end of file", _final_newline, policy.MINIFIED_OK),
    ("FMT-TAB-INDENT", "tab indentation", lambda t: _lines_where(t, _TAB_INDENT), policy.TAB_OK),
)


def _scan_text(ctx: Context, rule: str, find: _TextRule, exempt: tuple[str, ...]) -> Scan:
    hits: list[Hit] = []
    files = 0
    for path in ctx.tracked:
        if glob_any(path, (*policy.FORMAT_EXEMPT, *exempt)):
            continue
        text = ctx.text(path)
        if text is None:
            continue
        files += 1
        lines = find(text)
        if lines:
            hits.append(Hit(path, lines[0], rule, f"{len(lines)} line(s), first shown"))
    return Scan(files, tuple(hits))


def scan_empty(ctx: Context) -> Scan:
    hits = [
        Hit(p, 0, "TREE-EMPTY-FILE", "empty file")
        for p in ctx.tracked
        if (ctx.root / p).stat().st_size == 0 and basename(p) not in policy.EMPTY_OK
    ]
    return Scan(len(ctx.tracked), tuple(hits))


def scan_case_collision(ctx: Context) -> Scan:
    """Paths that differ only in case break checkouts on macOS and Windows."""
    seen: dict[str, str] = {}
    hits: list[Hit] = []
    for path in ctx.tracked:
        other = seen.setdefault(path.lower(), path)
        if other != path:
            hits.append(Hit(path, 0, "TREE-CASE-COLLISION", f"differs from {other} only in case"))
    return Scan(len(ctx.tracked), tuple(hits))


def scan_filenames(ctx: Context) -> Scan:
    pattern = re.compile(policy.FILENAME_OK)
    hits = [
        Hit(p, 0, "TREE-FILENAME", "spaces or unusual characters in the path")
        for p in ctx.index_modes
        if not pattern.fullmatch(p)
    ]
    return Scan(len(ctx.index_modes), tuple(hits))


def scan_modes(ctx: Context) -> Scan:
    """Symlinks, and executable bits on files that are not scripts."""
    hits: list[Hit] = []
    for path, mode in ctx.index_modes.items():
        if mode == _MODE_SYMLINK:
            hits.append(Hit(path, 0, "TREE-MODE", "symbolic link"))
        elif mode == _MODE_EXEC and (ctx.root / path).is_file():
            with (ctx.root / path).open("rb") as handle:
                if handle.read(len(_SHEBANG)) != _SHEBANG:
                    hits.append(Hit(path, 0, "TREE-MODE", "executable bit without a shebang"))
    return Scan(len(ctx.index_modes), tuple(hits))


def _png_text_keys(data: bytes) -> list[str]:
    keys: list[str] = []
    offset = len(_PNG_SIGNATURE)
    while offset + _PNG_HEAD.size <= len(data):
        length, kind = _PNG_HEAD.unpack_from(data, offset)
        body = data[offset + _PNG_HEAD.size : offset + _PNG_HEAD.size + length]
        if kind in {b"tEXt", b"iTXt", b"zTXt"}:
            keys.append(body.split(b"\0", 1)[0].decode("latin-1"))
        elif kind == b"eXIf":
            keys.append("eXIf")
        offset += length + _PNG_CHUNK_OVERHEAD
    return keys


def image_metadata(data: bytes) -> list[str]:
    """Metadata keys that can carry an author, camera, location or edit history."""
    if data.startswith(_JPEG_SOI):
        return ["Exif"] if _JPEG_EXIF.search(data[: policy.JPEG_HEADER_BYTES]) else []
    if data.startswith(_PNG_SIGNATURE):
        return [k for k in _png_text_keys(data) if k not in policy.PNG_TEXT_OK]
    return []


def scan_images(ctx: Context) -> Scan:
    paths = [p for p in ctx.tracked if p.lower().endswith(policy.IMAGE_SUFFIXES)]
    hits: list[Hit] = []
    for path in paths:
        keys = image_metadata((ctx.root / path).read_bytes())
        if keys:
            hits.append(Hit(path, 0, "TREE-IMAGE-METADATA", "metadata: " + ", ".join(keys)))
    return Scan(len(paths), tuple(hits))


def checks() -> tuple[Check, ...]:
    def text_rule(rule: str, find: _TextRule, exempt: tuple[str, ...]) -> Callable[[Context], Scan]:
        return lambda ctx: _scan_text(ctx, rule, find, exempt)

    return (
        *(
            Check(rule, "format", summary, text_rule(rule, find, exempt))
            for rule, summary, find, exempt in _TEXT_RULES
        ),
        Check("TREE-EMPTY-FILE", "tree", "empty files", scan_empty),
        Check("TREE-CASE-COLLISION", "tree", "paths equal up to case", scan_case_collision),
        Check("TREE-FILENAME", "tree", "spaces or odd characters in paths", scan_filenames),
        Check("TREE-MODE", "tree", "symlinks and stray executable bits", scan_modes),
        Check("TREE-IMAGE-METADATA", "tree", "EXIF or text metadata in images", scan_images),
    )
