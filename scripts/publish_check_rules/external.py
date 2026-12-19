"""Optional external scanners (secrets, spelling): used only when installed; the note says which ran."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from publish_check_rules import policy
from publish_check_rules.context import Context
from publish_check_rules.engine import glob_any
from publish_check_rules.model import Check, Hit, PublishCheckError, Scan

__all__ = ["checks"]

_GITLEAKS_TIMEOUT_S = 600
_SEMGREP_TIMEOUT_S = 180
_REDACT = "[redacted]"
_CODESPELL_TIMEOUT_S = 180
_CODESPELL_FOUND_EXIT = 65
_CODESPELL_LINE = re.compile(r"^(.+?):(\d+): (.+)$")
_ACTIONLINT_TIMEOUT_S = 120
_ACTIONLINT_LINE = re.compile(r"^(.+?):(\d+):\d+: (.+)$")
_ZIZMOR_TIMEOUT_S = 120
_ZIZMOR_LINE = re.compile(
    r"^::(?:error|warning|notice) file=(?P<file>[^,]+),line=(?P<line>\d+),[^:]*?title=(?P<title>[^:,]+)::(?P<msg>.*)$"
)
_BUILTIN_NOTE = "not installed or disabled; built-in regexes only"


def _run(argv: list[str], timeout_s: int, cwd: Path) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            argv, capture_output=True, text=True, check=False, timeout=timeout_s, cwd=cwd
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PublishCheckError(f"{argv[0]} could not run: {exc}") from exc


def scan_gitleaks(ctx: Context) -> Scan:
    """gitleaks over the full commit history."""
    exe = shutil.which("gitleaks")
    if exe is None or not ctx.external:
        return Scan(0, note=f"gitleaks {_BUILTIN_NOTE}")
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
        argv = [
            exe,
            "git",
            "--no-banner",
            "--redact",
            "--exit-code",
            "0",
            "--report-format",
            "json",
            "--report-path",
            str(report),
            str(ctx.root),
        ]
        done = _run(argv, _GITLEAKS_TIMEOUT_S, ctx.root)
        if done.returncode != 0:
            raise PublishCheckError(
                f"gitleaks failed ({done.returncode}): {done.stderr.strip()[:300]}"
            )
        findings = json.loads(report.read_text(encoding="utf-8") or "[]")
    hits = tuple(
        Hit(
            f["File"],
            int(f["StartLine"]),
            "HIST-SECRET-GITLEAKS",
            f"{f['RuleID']}: {f['Description']}",
            ref=str(f["Commit"])[:8],
        )
        for f in findings
    )
    return Scan(len(ctx.blobs), hits, note="gitleaks ran")


def scan_semgrep(ctx: Context) -> Scan:
    """semgrep p/secrets over the working tree; skipped (and said so) when it cannot run."""
    exe = shutil.which("semgrep")
    if exe is None or not ctx.external:
        return Scan(0, note=f"semgrep {_BUILTIN_NOTE}")
    argv = [exe, "scan", "--config", "p/secrets", "--json", "--quiet", "--metrics", "off", "."]
    done = _run(argv, _SEMGREP_TIMEOUT_S, ctx.root)
    try:
        payload = json.loads(done.stdout)
    except json.JSONDecodeError:
        return Scan(0, note=f"semgrep skipped: no JSON output (exit {done.returncode})")
    if payload.get("errors") and not payload.get("results"):
        return Scan(0, note="semgrep skipped: rules could not be fetched or applied")
    hits = tuple(
        Hit(
            r["path"],
            int(r["start"]["line"]),
            "TEXT-SECRET-SEMGREP",
            str(r["check_id"]).rsplit(".", 1)[-1],
        )
        for r in payload.get("results", [])
    )
    scanned = len(payload.get("paths", {}).get("scanned", []))
    return Scan(scanned, hits, note="semgrep p/secrets ran")


def scan_codespell(ctx: Context) -> Scan:
    """codespell's list of common misspellings over every tracked text file."""
    exe = shutil.which("codespell")
    if exe is None or not ctx.external:
        return Scan(0, note=f"codespell {_BUILTIN_NOTE}")
    paths = [
        p for p in ctx.tracked if ctx.text(p) is not None and not glob_any(p, policy.SPELL_EXEMPT)
    ]
    done = _run([exe, "--quiet-level", "2", "--", *paths], _CODESPELL_TIMEOUT_S, ctx.root)
    if done.returncode not in {0, _CODESPELL_FOUND_EXIT}:
        raise PublishCheckError(
            f"codespell failed ({done.returncode}): {done.stderr.strip()[:300]}"
        )
    hits = tuple(
        Hit(m.group(1), int(m.group(2)), "DOCS-SPELL", m.group(3))
        for m in (_CODESPELL_LINE.match(line) for line in done.stdout.splitlines())
        if m
    )
    return Scan(len(paths), hits, note="codespell ran")


def _workflow_paths(ctx: Context) -> list[str]:
    return [p for p in ctx.tracked if p.startswith(".github/workflows/") and p.endswith(".yml")]


def scan_actionlint(ctx: Context) -> Scan:
    """actionlint over the workflow files: syntax, expressions, shell steps."""
    exe = shutil.which("actionlint")
    paths = _workflow_paths(ctx)
    if exe is None or not ctx.external or not paths:
        return Scan(0, note=f"actionlint {_BUILTIN_NOTE}")
    done = _run([exe, "-no-color", *paths], _ACTIONLINT_TIMEOUT_S, ctx.root)
    if done.returncode not in {0, 1}:
        raise PublishCheckError(
            f"actionlint failed ({done.returncode}): {done.stderr.strip()[:300]}"
        )
    hits = tuple(
        Hit(m.group(1), int(m.group(2)), "CFG-ACTIONLINT", m.group(3))
        for m in (_ACTIONLINT_LINE.match(line) for line in done.stdout.splitlines())
        if m
    )
    return Scan(len(paths), hits, note="actionlint ran")


def scan_zizmor(ctx: Context) -> Scan:
    """zizmor's static security audit of the workflow files (offline: no network audits)."""
    exe = shutil.which("zizmor")
    paths = _workflow_paths(ctx)
    if exe is None or not ctx.external or not paths:
        return Scan(0, note=f"zizmor {_BUILTIN_NOTE}")
    done = _run([exe, "--offline", "--format=github", *paths], _ZIZMOR_TIMEOUT_S, ctx.root)
    hits = tuple(
        Hit(m["file"], int(m["line"]), "CFG-ZIZMOR", f"{m['title']}: {m['msg']}")
        for m in (_ZIZMOR_LINE.match(line) for line in done.stdout.splitlines())
        if m
    )
    if done.returncode != 0 and not hits and "::" not in done.stdout:
        raise PublishCheckError(f"zizmor failed ({done.returncode}): {done.stderr.strip()[:300]}")
    return Scan(len(paths), hits, note="zizmor ran")


def checks() -> tuple[Check, ...]:
    return (
        Check("CFG-ACTIONLINT", "config", "actionlint over the workflows", scan_actionlint),
        Check("CFG-ZIZMOR", "config", "zizmor security audit of the workflows", scan_zizmor),
        Check("DOCS-SPELL", "docs", "codespell misspellings", scan_codespell),
        Check("HIST-SECRET-GITLEAKS", "history", "gitleaks over history", scan_gitleaks),
        Check("TEXT-SECRET-SEMGREP", "tree", "semgrep p/secrets over the tree", scan_semgrep),
    )
