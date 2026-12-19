"""Pre-publication soundness gate: scans the working tree and the full git history.

Usage: uv run python scripts/publish_check.py [all|<group>|llm] [--no-external]
Groups: tree, format, docs, code, repo, history, commits, results, config ('all' runs every one).
Exits non-zero on any hit. Each hit prints as `file:line: rule-id: text`; `--list` names the rules.

`llm` is separate and advisory: it sends the README, docs index, command help, a results report,
docstrings and package metadata to an OpenAI-compatible server for an editorial review, keeps only
findings whose quote occurs in the text, and writes a ranked report outside the repository.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from publish_check_rules import GROUPS, all_checks
from publish_check_rules.allow import load_allow
from publish_check_rules.context import Context
from publish_check_rules.llm_report import LlmOptions, run_llm_review
from publish_check_rules.model import Check, Hit, PublishCheckError, Scan


def emit(line: str) -> None:
    sys.stdout.write(line + "\n")


ALLOW_RELPATH = "scripts/publish_check_allow.toml"
STALE_RULE = "ALLOW-STALE"
LLM_GROUP = "llm"
LLM_DEFAULT_URL = "http://localhost:8080"


def select(group: str) -> list[Check]:
    return [c for c in all_checks() if group in {"all", c.group}]


def run_checks(ctx: Context, checks: list[Check]) -> list[tuple[Check, Scan, list[Hit]]]:
    """Run each check and drop hits the allowlist covers."""
    out: list[str] = []
    for check in checks:
        scan = check.run(ctx)
        kept = [h for h in scan.hits if not ctx.allow.permits(check.rule, h.path)]
        out.append((check, scan, kept))
    return out


def stale_entries(ctx: Context, checks: list[Check]) -> list[Hit]:
    """Allowlist entries that name an unknown rule, or a ran rule they no longer match.

    Name rules are exempt: they match the name of whoever runs the check, so a fork matches nothing.
    """
    known = {c.rule for c in all_checks()}
    hits = [
        Hit(ctx.allow.source, 0, STALE_RULE, f"unknown rule {e.rule} ({e.file})")
        for e in ctx.allow.unknown_rules(known)
    ]
    ran = {c.rule for c in checks if not c.uses_identity}
    hits += [
        Hit(ctx.allow.source, 0, STALE_RULE, f"entry no longer matches: {e.rule} {e.file}")
        for e in ctx.allow.unused(ran)
    ]
    return hits


def report(results: list[tuple[Check, Scan, list[Hit]]], stale: list[Hit]) -> int:
    for _, _, hits in results:
        for hit in hits:
            emit(hit.render())
    for hit in stale:
        emit(hit.render())
    emit("---")
    for check, scan, hits in results:
        state = "FAIL" if hits else "ok  "
        note = f"  [{scan.note}]" if scan.note else ""
        emit(
            f"{state} {check.rule:<26} files={scan.files:<5} hits={len(hits):<4} {check.summary}{note}"
        )
    total = sum(len(h) for _, _, h in results) + len(stale)
    emit(f"{len(results)} checks, {total} hits")
    return 1 if total else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("group", nargs="?", default="all", choices=["all", *GROUPS, LLM_GROUP])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--allow", type=Path, help=f"allowlist (default <root>/{ALLOW_RELPATH})")
    parser.add_argument("--list", action="store_true", help="print rule ids and exit")
    parser.add_argument(
        "--no-external", action="store_true", help="skip gitleaks, semgrep, codespell and uv"
    )
    llm = parser.add_argument_group("llm review (group 'llm'; advisory, never part of 'all')")
    llm.add_argument("--llm-url", default=LLM_DEFAULT_URL, help="OpenAI-compatible server")
    llm.add_argument("--llm-model", default="", help="model id (default: the first one served)")
    llm.add_argument("--llm-out", type=Path, help="report path (default /tmp/...)")
    return parser


def run_llm(ctx: Context, args: argparse.Namespace) -> int:
    out = args.llm_out or Path(tempfile.gettempdir()) / f"publish_check_llm_{ctx.root.name}.md"
    for line in run_llm_review(ctx, LlmOptions(args.llm_url, args.llm_model, out)):
        emit(line)
    return 0


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    if args.list:
        for check in select(args.group):
            emit(f"{check.group} {check.rule} {check.summary}")
        return 0
    root: Path = args.root.resolve()
    allow = load_allow(args.allow or root / ALLOW_RELPATH)
    ctx = Context(root, allow, external=not args.no_external)
    if args.group == LLM_GROUP:
        return run_llm(ctx, args)
    checks = select(args.group)
    results = run_checks(ctx, checks)
    return report(results, stale_entries(ctx, checks))


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except PublishCheckError as exc:
        sys.stderr.write(f"publish_check: error: {exc}\n")
        sys.exit(2)
