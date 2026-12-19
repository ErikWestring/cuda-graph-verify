"""Pick the repository parts a first-time visitor reads, most visible first, for the LLM review."""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import tomllib
from dataclasses import dataclass
from posixpath import basename, dirname

from publish_check_rules import policy
from publish_check_rules.context import Context
from publish_check_rules.engine import glob_any

__all__ = ["Part", "chunk", "collect_parts"]

_HELP_TIMEOUT_S = 60
_HELP_COLUMNS = "100"
_FLUSH_FRACTION = 0.75


@dataclass(frozen=True)
class Part:
    """Text sent in one review call; `path` and `first_line` locate quotes ('' for generated text)."""

    label: str
    role: str
    text: str
    path: str = ""
    first_line: int = 1


def chunk(lines: list[str], max_chars: int) -> list[tuple[int, str]]:
    """(0-based start line, text) pieces under `max_chars`, cut at blank lines where possible."""
    out: list[tuple[int, str]] = []
    start, size, buf = 0, 0, []
    for index, line in enumerate(lines):
        late_blank = not line.strip() and size > max_chars * _FLUSH_FRACTION
        if buf and (size + len(line) > max_chars or late_blank):
            out.append((start, "\n".join(buf)))
            start, size, buf = index, 0, []
        buf.append(line)
        size += len(line) + 1
    if "".join(buf).strip():
        out.append((start, "\n".join(buf)))
    return out


def _file_parts(ctx: Context, path: str, role: str, skip_lines: int = 0) -> list[Part]:
    lines = (ctx.text(path) or "").splitlines()[skip_lines:]
    pieces = chunk(lines, policy.LLM_CHUNK_CHARS)
    return [
        Part(
            f"{path} ({i}/{len(pieces)})" if len(pieces) > 1 else path,
            role,
            text,
            path,
            skip_lines + start + 1,
        )
        for i, (start, text) in enumerate(pieces, 1)
    ]


def _readme_parts(ctx: Context) -> list[Part]:
    if "README.md" not in ctx.tracked:
        return []
    lines = (ctx.text("README.md") or "").splitlines()
    front = "\n".join(lines[: policy.LLM_FRONT_LINES])
    head = Part("README.md first screen", policy.LLM_ROLES["readme_front"], front, "README.md")
    rest = _file_parts(ctx, "README.md", policy.LLM_ROLES["readme"], policy.LLM_FRONT_LINES)
    return [head, *rest]


def _pyproject(ctx: Context) -> dict[str, object]:
    text = ctx.text("pyproject.toml") if "pyproject.toml" in ctx.tracked else None
    project = tomllib.loads(text).get("project", {}) if text else {}
    return {str(k): v for k, v in project.items()} if isinstance(project, dict) else {}


def _metadata_part(ctx: Context) -> list[Part]:
    project = _pyproject(ctx)
    fields = {k: project[k] for k in ("name", "description", "keywords") if k in project}
    if not fields:
        return []
    text = "\n".join(f"{k}: {v}" for k, v in fields.items())
    return [Part("pyproject metadata", policy.LLM_ROLES["metadata"], text)]


def _help_parts(ctx: Context) -> tuple[list[Part], list[str]]:
    scripts = _pyproject(ctx).get("scripts", {})
    parts: list[Part] = []
    notes: list[str] = []
    for name in sorted(scripts) if isinstance(scripts, dict) else []:
        exe = shutil.which(str(name))
        if exe is None:
            notes.append(f"command {name} not on PATH: its --help was not reviewed")
            continue
        env = {**os.environ, "COLUMNS": _HELP_COLUMNS, "NO_COLOR": "1", "TERM": "dumb"}
        done = subprocess.run(
            [exe, "--help"],
            capture_output=True,
            text=True,
            check=False,
            timeout=_HELP_TIMEOUT_S,
            cwd=ctx.root,
            env=env,
        )
        if done.returncode != 0 or not done.stdout.strip():
            notes.append(f"{name} --help exited {done.returncode}: not reviewed")
            continue
        parts.append(Part(f"{name} --help", policy.LLM_ROLES["cli_help"], done.stdout))
    return parts, notes


def _docstring_part(ctx: Context) -> list[Part]:
    items: list[str] = []
    for path in (
        p for p in ctx.tracked if p.endswith(".py") and glob_any(p, policy.LLM_SOURCE_GLOBS)
    ):
        tree = ast.parse(ctx.text(path) or "")
        nodes = [
            tree,
            *(
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef | ast.ClassDef) and not n.name.startswith("_")
            ),
        ]
        for node in nodes:
            doc = ast.get_docstring(node)
            if doc:
                name = path if isinstance(node, ast.Module) else f"{path} :: {node.name}"
                items.append(f"{name}\n{doc}")
    text = "\n\n".join(items[: policy.LLM_DOCSTRING_ITEMS])[: policy.LLM_CHUNK_CHARS]
    return [Part("docstring sample", policy.LLM_ROLES["docstrings"], text)] if text else []


def _first_match(ctx: Context, globs: tuple[str, ...]) -> list[str]:
    return [p for p in ctx.tracked if glob_any(p, globs)][:1]


def _other_docs(ctx: Context, done: set[str]) -> list[str]:
    """Root and top-level docs/ pages not reviewed yet, root first."""
    root_docs = [p for p in ctx.tracked if "/" not in p and p.endswith(".md")]
    docs = [p for p in ctx.tracked if dirname(p) == "docs" and p.endswith(".md")]
    return [
        p for p in (*root_docs, *docs) if p not in done and basename(p) not in policy.LLM_SKIP_DOCS
    ]


def collect_parts(ctx: Context) -> tuple[list[Part], list[str]]:
    """Parts in review priority order, plus notes on what could not be collected.

    Order: README first screen, the rest of the README, the docs index, command help, one results
    report, a docstring sample, package metadata, then the remaining top-level docs.
    """
    index = _first_match(ctx, policy.LLM_DOC_INDEX)
    report = _first_match(ctx, policy.LLM_REPORT_GLOBS)
    help_parts, notes = _help_parts(ctx)
    parts = [
        *_readme_parts(ctx),
        *(p for path in index for p in _file_parts(ctx, path, policy.LLM_ROLES["doc_index"])),
        *help_parts,
        *(p for path in report for p in _file_parts(ctx, path, policy.LLM_ROLES["report"])),
        *_docstring_part(ctx),
        *_metadata_part(ctx),
    ]
    for path in _other_docs(ctx, {"README.md", *index, *report}):
        parts.extend(_file_parts(ctx, path, policy.LLM_ROLES["doc"]))
    return parts, notes
