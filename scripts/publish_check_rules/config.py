"""Config rules: ignore files, forbidden tools, dependency pinning, lint gate and CI hardening."""

from __future__ import annotations

import re
import shutil
import subprocess
import tomllib
from collections.abc import Iterator

from publish_check_rules import policy
from publish_check_rules.context import Context
from publish_check_rules.engine import LineRule, compile_words, glob_any, tree_check
from publish_check_rules.model import Check, Hit, Scan

__all__ = ["checks"]

_PIN = re.compile(r"^[A-Za-z0-9._-]+(?:\[[^\]]+\])?\s*==\s*[0-9][^\s,;]*\s*(?:;.*)?$")
_USES = re.compile(r"^\s*-?\s*uses:\s*(\S+)")
_SHA_REF = re.compile(rf"@[0-9a-f]{{{policy.HEX_SHA_LEN}}}(?:\s|$)")
_UV_LOCK_TIMEOUT_S = 120


def _lines(ctx: Context, path: str) -> list[str]:
    return (ctx.text(path) or "").splitlines() if path in ctx.tracked else []


def _ignore_lines(text: str) -> list[str]:
    return [s for s in (ln.strip() for ln in text.splitlines()) if s and not s.startswith("#")]


def scan_ignore_exclude(ctx: Context) -> Scan:
    """Every line in .git/info/exclude must also be in .gitignore (clones lack the exclude file)."""
    exclude = ctx.root / ".git" / "info" / "exclude"
    if not exclude.is_file():
        return Scan(0)
    ignored = set(_ignore_lines("\n".join(_lines(ctx, ".gitignore"))))
    hits = [
        Hit(".git/info/exclude", n, "CFG-IGNORE-EXCLUDE", f"'{ln}' is not in .gitignore")
        for n, ln in enumerate(exclude.read_text(encoding="utf-8").splitlines(), 1)
        if ln.strip() and not ln.startswith("#") and ln.strip() not in ignored
    ]
    return Scan(1, tuple(hits))


def scan_ignore_required(ctx: Context) -> Scan:
    ignored = set(_ignore_lines("\n".join(_lines(ctx, ".gitignore"))))
    hits = [
        Hit(".gitignore", 0, "CFG-IGNORE-REQUIRED", f"missing entry {e}")
        for e in policy.REQUIRED_GITIGNORE
        if e not in ignored
    ]
    return Scan(1, tuple(hits))


def scan_ignore_uv_lock(ctx: Context) -> Scan:
    ignored = set(_ignore_lines("\n".join(_lines(ctx, ".gitignore"))))
    if "*.lock" in ignored and policy.UV_LOCK_EXEMPTION not in ignored:
        return Scan(
            1, (Hit(".gitignore", 0, "CFG-IGNORE-UV-LOCK", "*.lock ignores uv.lock; add !uv.lock"),)
        )
    return Scan(1)


def _pyproject(ctx: Context) -> dict[str, object] | None:
    text = ctx.text("pyproject.toml") if "pyproject.toml" in ctx.tracked else None
    return tomllib.loads(text) if text is not None else None


def _table(node: object, *keys: str) -> dict[str, object]:
    for key in keys:
        node = node.get(key, {}) if isinstance(node, dict) else {}
    return node if isinstance(node, dict) else {}


def _strings(node: object) -> list[str]:
    return [s for s in node if isinstance(s, str)] if isinstance(node, list) else []


def _dependency_specs(data: dict[str, object]) -> Iterator[str]:
    project = _table(data, "project")
    yield from _strings(project.get("dependencies"))
    for group in (
        *_table(project, "optional-dependencies").values(),
        *_table(data, "dependency-groups").values(),
    ):
        yield from _strings(group)


def _line_of(text: str, needle: str) -> int:
    for number, line in enumerate(text.splitlines(), 1):
        if needle in line:
            return number
    return 0


def scan_deps_pin(ctx: Context) -> Scan:
    data = _pyproject(ctx)
    if data is None:
        return Scan(0)
    text = ctx.text("pyproject.toml") or ""
    hits = [
        Hit("pyproject.toml", _line_of(text, spec), "DEPS-PIN", f"not pinned with ==: {spec}")
        for spec in _dependency_specs(data)
        if not _PIN.match(spec)
    ]
    return Scan(1, tuple(hits))


def scan_deps_sync_locked(ctx: Context) -> Scan:
    paths = [p for p in ctx.tracked if glob_any(p, ("Makefile", ".github/*"))]
    hits = [
        Hit(p, n, "DEPS-SYNC-LOCKED", "uv sync without --locked")
        for p in paths
        for n, ln in enumerate(_lines(ctx, p), 1)
        if "uv sync" in ln and "--locked" not in ln
    ]
    return Scan(len(paths), tuple(hits))


def scan_deps_lock(ctx: Context) -> Scan:
    if "pyproject.toml" not in ctx.tracked or not ctx.external:
        return Scan(0, note="uv lock check skipped (no pyproject or external tools disabled)")
    exe = shutil.which("uv")
    if exe is None:
        return Scan(0, note="uv not installed: lock check skipped")
    done = subprocess.run(
        [exe, "lock", "--check", "--offline"],
        cwd=ctx.root,
        capture_output=True,
        text=True,
        check=False,
        timeout=_UV_LOCK_TIMEOUT_S,
    )
    if done.returncode == 0:
        return Scan(1, note="uv lock --check passed")
    reason = (done.stderr.strip().splitlines() or ["uv lock --check failed"])[-1]
    return Scan(1, (Hit("uv.lock", 0, "DEPS-LOCK-CHECK", reason),))


def _ruff_selected(data: dict[str, object]) -> set[str]:
    ruff = _table(data, "tool", "ruff")
    lint = _table(ruff, "lint")
    explicit = [*_strings(ruff.get("select")), *_strings(lint.get("select"))]
    extra = _strings(lint.get("extend-select"))
    return set(explicit or ["E", "F"]) | set(extra)


def scan_ruff_select(ctx: Context) -> Scan:
    data = _pyproject(ctx)
    if data is None:
        return Scan(0)
    selected = _ruff_selected(data)
    if "ALL" in selected:
        return Scan(1)
    hits = [
        Hit("pyproject.toml", 0, "CFG-RUFF-SELECT", f"ruff rule family {c} is not selected")
        for c in policy.RUFF_REQUIRED
        if c not in selected
    ]
    return Scan(1, tuple(hits))


def scan_gate_exclude(ctx: Context) -> Scan:
    data = _pyproject(ctx)
    if data is None:
        return Scan(0)
    pyright = _table(data, "tool", "basedpyright")
    found = (
        ("basedpyright exclude", _strings(pyright.get("exclude"))),
        ("basedpyright ignore", _strings(pyright.get("ignore"))),
        ("coverage omit", _strings(_table(data, "tool", "coverage", "run").get("omit"))),
    )
    text = ctx.text("pyproject.toml") or ""
    hits = [
        Hit("pyproject.toml", _line_of(text, item), "CFG-GATE-EXCLUDE", f"{label}: {item}")
        for label, items in found
        for item in items
    ]
    return Scan(1, tuple(hits))


def _workflows(ctx: Context) -> list[str]:
    return [p for p in ctx.tracked if re.fullmatch(r"\.github/workflows/[^/]+\.ya?ml", p)]


def scan_ci_pinned(ctx: Context) -> Scan:
    paths = _workflows(ctx)
    hits = []
    for path in paths:
        for number, line in enumerate(_lines(ctx, path), 1):
            match = _USES.match(line)
            if (
                match
                and not match.group(1).startswith(("./", "docker://"))
                and not _SHA_REF.search(match.group(1) + " ")
            ):
                hits.append(
                    Hit(
                        path,
                        number,
                        "CI-USES-PINNED",
                        f"not pinned to a commit sha: {match.group(1)}",
                    )
                )
    return Scan(len(paths), tuple(hits))


def scan_ci_permissions(ctx: Context) -> Scan:
    paths = _workflows(ctx)
    hits = [
        Hit(p, 1, "CI-PERMISSIONS", "no top-level permissions block")
        for p in paths
        if not re.search(r"^permissions:", ctx.text(p) or "", re.MULTILINE)
    ]
    return Scan(len(paths), tuple(hits))


def scan_ci_recipes(ctx: Context) -> Scan:
    paths = _workflows(ctx)
    hits = [
        Hit(p, 0, "CI-RECIPES-GLOB", "recipes job must iterate configs/*.toml by glob")
        for p in paths
        if re.search(r"^  recipes:", ctx.text(p) or "", re.MULTILINE)
        and "configs/*.toml" not in (ctx.text(p) or "")
    ]
    return Scan(len(paths), tuple(hits))


def scan_ci_credentials(ctx: Context) -> Scan:
    paths = _workflows(ctx)
    hits = []
    for path in paths:
        lines = _lines(ctx, path)
        for index, line in enumerate(lines):
            if "actions/checkout@" not in line:
                continue
            step = "\n".join(lines[index : index + 6])
            if "persist-credentials: false" not in step:
                hits.append(
                    Hit(path, index + 1, "CI-CHECKOUT-CREDENTIALS", "checkout keeps credentials")
                )
    return Scan(len(paths), tuple(hits))


def scan_ci_target(ctx: Context) -> Scan:
    paths = _workflows(ctx)
    hits = [
        Hit(p, n, "CI-PR-TARGET", "pull_request_target runs with write access")
        for p in paths
        for n, ln in enumerate(_lines(ctx, p), 1)
        if "pull_request_target" in ln
    ]
    return Scan(len(paths), tuple(hits))


def checks() -> tuple[Check, ...]:
    tools = LineRule(
        "CFG-FORBIDDEN-TOOLS",
        "forbidden tools in build config",
        "config",
        compile_words(policy.FORBIDDEN_TOOLS),
        scope=policy.TOOL_SCOPE,
    )
    entries = (
        ("CFG-IGNORE-EXCLUDE", "local excludes mirrored in .gitignore", scan_ignore_exclude),
        ("CFG-IGNORE-REQUIRED", "required .gitignore entries", scan_ignore_required),
        ("CFG-IGNORE-UV-LOCK", "*.lock exempts uv.lock", scan_ignore_uv_lock),
        ("DEPS-PIN", "dependencies pinned with ==", scan_deps_pin),
        ("DEPS-SYNC-LOCKED", "uv sync uses --locked", scan_deps_sync_locked),
        ("DEPS-LOCK-CHECK", "uv lock --check", scan_deps_lock),
        ("CFG-RUFF-SELECT", "ruff rule families", scan_ruff_select),
        ("CFG-GATE-EXCLUDE", "type-check or coverage exclusions", scan_gate_exclude),
        ("CI-USES-PINNED", "actions pinned to a sha", scan_ci_pinned),
        ("CI-PERMISSIONS", "top-level workflow permissions", scan_ci_permissions),
        ("CI-RECIPES-GLOB", "recipes job globs configs", scan_ci_recipes),
        ("CI-CHECKOUT-CREDENTIALS", "checkout drops credentials", scan_ci_credentials),
        ("CI-PR-TARGET", "no pull_request_target", scan_ci_target),
    )
    return (tree_check(tools), *(Check(r, "config", s, fn) for r, s, fn in entries))
