"""Shipped-results rules: completeness per config, env metadata, README numbers and formats."""

from __future__ import annotations

import json
import re
from posixpath import basename

from publish_check_rules import patterns as pat
from publish_check_rules import policy
from publish_check_rules.context import Context
from publish_check_rules.engine import glob_any
from publish_check_rules.gitio import git_text
from publish_check_rules.model import Check, Hit, Scan

__all__ = ["checks"]

_NO_VALUE = {"", "n/a", "na", "none", "unknown"}


def _stems(ctx: Context) -> list[str]:
    return [
        basename(p)[: -len(".toml")]
        for p in ctx.tracked
        if p.startswith("configs/")
        and p.count("/") == 1
        and p.endswith(".toml")
        and basename(p) != "suite.toml"
    ]


def _load(ctx: Context, path: str) -> object:
    text = ctx.text(path)
    return json.loads(text) if text is not None else None


def scan_dir_exists(ctx: Context) -> Scan:
    stems = _stems(ctx)
    hits = [
        Hit(f"configs/{s}.toml", 0, "RESULTS-DIR-EXISTS", f"no files under results/{s}/")
        for s in stems
        if not any(p.startswith(f"results/{s}/") for p in ctx.tracked)
    ]
    return Scan(len(stems), tuple(hits))


def scan_dir_tracked(ctx: Context) -> Scan:
    hits = []
    for stem in _stems(ctx):
        status = git_text(ctx.root, ["status", "--porcelain", "--", f"results/{stem}"])
        hits.extend(
            Hit(line[3:], 0, "RESULTS-TRACKED", f"uncommitted change ({line[:2].strip()})")
            for line in status.splitlines()
        )
    return Scan(len(_stems(ctx)), tuple(hits))


def scan_files(ctx: Context) -> Scan:
    hits = []
    known = set(ctx.tracked)
    for stem in _stems(ctx):
        base = f"results/{stem}"
        if not any(p.startswith(base + "/") for p in known):
            continue
        missing = [f for f in policy.RESULT_FILES if f"{base}/{f}" not in known]
        hits.extend(Hit(base, 0, "RESULTS-FILES", f"missing {f}") for f in missing)
    return Scan(len(_stems(ctx)), tuple(hits))


def scan_env_git(ctx: Context) -> Scan:
    hits = []
    paths = [p for p in ctx.tracked if re.fullmatch(r"results/[^/]+/env\.json", p)]
    for path in paths:
        env = _load(ctx, path)
        sha = str(env.get("git_commit", "")) if isinstance(env, dict) else ""
        if sha.strip().lower() in _NO_VALUE:
            hits.append(Hit(path, 0, "RESULTS-ENV-GIT", "git_commit is missing or n/a"))
        elif isinstance(env, dict) and env.get("git_dirty") is True:
            hits.append(Hit(path, 0, "RESULTS-ENV-GIT", "recorded from a dirty working tree"))
    return Scan(len(paths), tuple(hits))


def _json_docs(ctx: Context) -> list[str]:
    return [p for p in ctx.tracked if p.startswith("results/") and p.endswith((".json", ".jsonl"))]


def _reject_constant(name: str) -> object:
    """Python's json accepts NaN and Infinity; strict JSON parsers do not."""
    raise ValueError(f"{name} is not valid JSON")


def scan_json_valid(ctx: Context) -> Scan:
    hits = []
    paths = _json_docs(ctx)
    for path in paths:
        text = ctx.text(path) or ""
        chunks = text.splitlines() if path.endswith(".jsonl") else [text]
        for number, chunk in enumerate(chunks, 1):
            try:
                json.loads(chunk, parse_constant=_reject_constant)
            except json.JSONDecodeError as exc:
                hits.append(Hit(path, number, "RESULTS-JSON-VALID", f"invalid JSON: {exc.msg}"))
                break
            except ValueError as exc:
                hits.append(Hit(path, number, "RESULTS-JSON-VALID", f"invalid JSON: {exc}"))
                break
    return Scan(len(paths), tuple(hits))


def _long_strings(node: object) -> list[str]:
    if isinstance(node, str):
        return [node] if len(node) > policy.RESULT_STRING_MAX_CHARS else []
    values = node.values() if isinstance(node, dict) else node if isinstance(node, list) else []
    return [s for v in values for s in _long_strings(v)]


def scan_long_strings(ctx: Context) -> Scan:
    """A long JSON string value is probably corpus text."""
    paths = [
        p for p in ctx.tracked if glob_any(p, policy.LONG_STRING_FILES) and p.endswith(".json")
    ]
    hits = []
    for path in paths:
        try:
            found = _long_strings(_load(ctx, path))
        except json.JSONDecodeError:
            continue
        hits.extend(
            Hit(path, 0, "RESULTS-LONG-STRING", f"{len(s)}-char string: {s[:40]!r}") for s in found
        )
    return Scan(len(paths), tuple(hits))


def _json_floats(value: object) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, int | float):
        return [float(value)]
    if isinstance(value, dict):
        return [f for v in value.values() for f in _json_floats(v)]
    if isinstance(value, list):
        return [f for v in value for f in _json_floats(v)]
    return []


def _reported(ctx: Context) -> tuple[set[str], list[float]]:
    """Whole number tokens of every report.md, and every number of every results.json or profile summary.json."""
    tokens: set[str] = set()
    floats: list[float] = []
    for path in ctx.tracked:
        if re.fullmatch(r"results/[^/]+/report\.md", path):
            tokens.update(re.findall(pat.README_DECIMAL, ctx.text(path) or ""))
        elif re.fullmatch(r"results/[^/]+/(results|[^/]+/summary)\.json", path):
            try:
                floats.extend(_json_floats(_load(ctx, path)))
            except json.JSONDecodeError:
                continue  # RESULTS-JSON-VALID reports it
    return tokens, floats


def _is_reported(claim: str, tokens: set[str], floats: list[float]) -> bool:
    """A README number must be a report token or a results value rounded to its decimals.

    A substring test would accept a prefix of a longer float or a truncation of a value."""
    if claim in tokens:
        return True
    decimals = len(claim.split(".", 1)[1])
    return any(f"{value:.{decimals}f}" == claim for value in floats)


def scan_readme_numbers(ctx: Context) -> Scan:
    if "README.md" not in ctx.tracked:
        return Scan(0)
    tokens, floats = _reported(ctx)
    hits = []
    for number, line in enumerate((ctx.text("README.md") or "").splitlines(), 1):
        hits.extend(
            Hit(
                "README.md", number, "README-NUMBERS", f"{m.group(0)} not found in any results file"
            )
            for m in re.finditer(pat.README_DECIMAL, line)
            if not _is_reported(m.group(0), tokens, floats)
        )
    return Scan(1, tuple(hits))


def scan_readme_formats(ctx: Context) -> Scan:
    if "README.md" not in ctx.tracked:
        return Scan(0)
    configs = "\n".join(ctx.text(p) or "" for p in ctx.tracked if p.startswith("configs/")).lower()
    hits = []
    for number, line in enumerate((ctx.text("README.md") or "").splitlines(), 1):
        hits.extend(
            Hit("README.md", number, "README-FORMATS", f"{fmt} is not used by any config")
            for fmt in pat.CHECKPOINT_FORMATS
            if re.search(rf"\b{re.escape(fmt)}\b", line) and fmt.lower() not in configs
        )
    return Scan(1, tuple(hits))


def checks() -> tuple[Check, ...]:
    return (
        Check("RESULTS-DIR-EXISTS", "results", "results directory per config", scan_dir_exists),
        Check("RESULTS-TRACKED", "results", "results fully committed", scan_dir_tracked),
        Check("RESULTS-FILES", "results", "required result files present", scan_files),
        Check("RESULTS-ENV-GIT", "results", "env.json records a clean git sha", scan_env_git),
        Check("RESULTS-JSON-VALID", "results", "result JSON parses", scan_json_valid),
        Check("RESULTS-LONG-STRING", "results", "long strings in result JSON", scan_long_strings),
        Check(
            "README-NUMBERS", "results", "README decimals appear in results", scan_readme_numbers
        ),
        Check("README-FORMATS", "results", "README formats appear in configs", scan_readme_formats),
    )
