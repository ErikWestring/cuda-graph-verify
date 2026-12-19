"""Working-tree hygiene: file sizes, forbidden paths, notebooks, untracked files."""

from __future__ import annotations

import json
import re
from functools import partial
from posixpath import basename, dirname

from publish_check_rules import policy
from publish_check_rules.context import Context
from publish_check_rules.model import Check, Hit, Scan

__all__ = ["checks", "deny_hits"]

_KB = 1000


def _kb(size_bytes: int) -> int:
    return size_bytes // _KB


def scan_size_max(ctx: Context) -> Scan:
    hits = []
    for path in ctx.tracked:
        size = (ctx.root / path).stat().st_size
        if size > policy.MAX_FILE_BYTES and basename(path) != "uv.lock":
            hits.append(
                Hit(
                    path,
                    0,
                    "TREE-SIZE-MAX",
                    f"{_kb(size)} KB exceeds {_kb(policy.MAX_FILE_BYTES)} KB",
                )
            )
    return Scan(len(ctx.tracked), tuple(hits))


def scan_size_medium(ctx: Context) -> Scan:
    """Files of 100-500 KB need an allowlist entry whose reason names the generator."""
    hits = []
    for path in ctx.tracked:
        size = (ctx.root / path).stat().st_size
        if (
            policy.MEDIUM_FILE_BYTES <= size <= policy.MAX_FILE_BYTES
            and basename(path) != "uv.lock"
        ):
            hits.append(
                Hit(path, 0, "TREE-SIZE-MEDIUM", f"{_kb(size)} KB needs an allowlist reason")
            )
    return Scan(len(ctx.tracked), tuple(hits))


def deny_hits(paths: list[str], rule: str, regex: str) -> list[Hit]:
    pattern = re.compile(regex)
    return [Hit(p, 0, rule, "path is not publishable") for p in paths if pattern.search(p)]


def scan_deny(ctx: Context, rule: str, regex: str) -> Scan:
    return Scan(len(ctx.tracked), tuple(deny_hits(ctx.tracked, rule, regex)))


def scan_gitkeep(ctx: Context) -> Scan:
    """A .gitkeep next to other files is leftover scaffolding."""
    hits = []
    for path in ctx.tracked:
        if basename(path) != ".gitkeep":
            continue
        folder = dirname(path)
        if any(p != path and dirname(p) == folder for p in ctx.tracked):
            hits.append(Hit(path, 0, "TREE-GITKEEP", ".gitkeep in a non-empty directory"))
    return Scan(len(ctx.tracked), tuple(hits))


def _notebook_dirty(raw: str) -> str:
    try:
        notebook = json.loads(raw)
    except json.JSONDecodeError as exc:
        return f"notebook is not valid JSON: {exc.msg}"
    if not isinstance(notebook, dict):
        return "notebook is not a JSON object"
    cells = list(notebook.get("cells", []))
    for sheet in notebook.get("worksheets", []):  # nbformat 3 nests its cells in worksheets
        cells.extend(sheet.get("cells", []))
    for cell in cells:
        if cell.get("outputs"):
            return "code cell has stored outputs"
        if cell.get("execution_count") is not None or cell.get("prompt_number") is not None:
            return "code cell has an execution count"
    return ""


def scan_notebooks(ctx: Context) -> Scan:
    paths = [p for p in ctx.tracked if p.endswith(".ipynb")]
    hits = []
    for path in paths:
        text = ctx.text(path)
        reason = _notebook_dirty(text) if text is not None else ""
        if reason:
            hits.append(Hit(path, 0, "TREE-NOTEBOOK-OUTPUT", reason))
    return Scan(len(paths), tuple(hits))


def scan_untracked(ctx: Context) -> Scan:
    hits = [Hit(p, 0, "TREE-UNTRACKED", "untracked and not ignored") for p in ctx.untracked]
    return Scan(len(ctx.tracked), tuple(hits))


def checks() -> tuple[Check, ...]:
    deny = tuple(
        Check(rule, "tree", summary, partial(scan_deny, rule=rule, regex=regex))
        for rule, summary, regex in policy.DENY_PATHS
    )
    return (
        Check("TREE-SIZE-MAX", "tree", "tracked file over the size cap", scan_size_max),
        Check(
            "TREE-SIZE-MEDIUM", "tree", "mid-size file without allowlist reason", scan_size_medium
        ),
        *deny,
        Check("TREE-GITKEEP", "tree", ".gitkeep in a non-empty directory", scan_gitkeep),
        Check("TREE-NOTEBOOK-OUTPUT", "tree", "notebook with stored outputs", scan_notebooks),
        Check("TREE-UNTRACKED", "tree", "untracked files that are not ignored", scan_untracked),
    )
