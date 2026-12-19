"""Run the optional LLM review and write a ranked markdown report outside the repository."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import httpx

from publish_check_rules.context import Context
from publish_check_rules.llm_parts import collect_parts
from publish_check_rules.llm_prompts import Criterion, Finding, Severity
from publish_check_rules.llm_review import (
    MAX_CALLS,
    PartResult,
    probe_model,
    quote_line,
    review_parts,
)
from publish_check_rules.model import PublishCheckError

__all__ = ["LlmOptions", "rank", "render", "run_llm_review"]

_TIMEOUT_S = 600.0
_SEVERITY_RANK = {Severity.HIGH: 0, Severity.MEDIUM: 1, Severity.LOW: 2}
_SUMMARY_TOP = 5


@dataclass(frozen=True)
class LlmOptions:
    url: str
    model: str
    out: Path


@dataclass(frozen=True)
class Ranked:
    order: int
    where: str
    finding: Finding


def rank(results: list[PartResult]) -> list[Ranked]:
    """Verified findings, most severe first, then by how visible the part is."""
    ranked: list[Ranked] = []
    for order, result in enumerate(results):
        for finding in result.kept:
            line = quote_line(result.part, finding.quote)
            where = f"{result.part.path}:{line}" if result.part.path and line else result.part.label
            ranked.append(Ranked(order, where, finding))
    return sorted(ranked, key=lambda r: (_SEVERITY_RANK[r.finding.severity], r.order))


def _score_table(results: list[PartResult]) -> list[str]:
    reviewed = [r.review for r in results if r.review is not None]
    if not reviewed:
        return ["No part was scored."]
    rows = ["| criterion | mean | lowest |", "| --- | --- | --- |"]
    for criterion in Criterion:
        values = [r.scores[criterion] for r in reviewed]
        rows.append(f"| {criterion.value} | {mean(values):.1f} | {min(values)} |")
    return rows


def _finding_lines(ranked: list[Ranked]) -> list[str]:
    lines: list[str] = []
    for number, item in enumerate(ranked, 1):
        f = item.finding
        lines += [
            f"### {number}. [{f.severity.value}] {f.criterion.value}: {item.where}",
            "",
            f"> {f.quote}",
            "",
            f"- Problem: {f.problem}",
            f"- Fix: {f.fix}",
            "",
        ]
    return lines


def render(results: list[PartResult], notes: list[str], model: str) -> str:
    ranked = rank(results)
    calls = sum(r.calls for r in results)
    dropped = sum(len(r.dropped) for r in results)
    parts = [
        f"- {r.part.label}: " + (r.error or f"{len(r.kept)} kept, {len(r.dropped)} dropped")
        for r in results
    ]
    return "\n".join(
        [
            "# LLM review of the visitor-facing text",
            "",
            f"Model `{model}`, {calls} of {MAX_CALLS} calls, {len(ranked)} findings kept, "
            f"{dropped} dropped because their quote is not in the text.",
            "",
            "## Scores (1-5)",
            "",
            *_score_table(results),
            "",
            "## Findings, most severe first",
            "",
            *(_finding_lines(ranked) or ["None."]),
            "",
            "## Parts",
            "",
            *parts,
            *(f"- note: {n}" for n in notes),
            "",
        ]
    )


def _check_out(root: Path, out: Path) -> Path:
    resolved = out.resolve()
    if resolved.is_relative_to(root):
        raise PublishCheckError(f"--llm-out {out} is inside the repository; write it elsewhere")
    return resolved


def run_llm_review(ctx: Context, options: LlmOptions) -> list[str]:
    """Review the repository; returns the summary lines to print."""
    out = _check_out(ctx.root, options.out)
    parts, notes = collect_parts(ctx)
    with httpx.Client(base_url=options.url, timeout=_TIMEOUT_S) as client:
        model = probe_model(client, options.model)
        results = review_parts(client, model, ctx.root.name, parts)
    out.write_text(render(results, notes, model), encoding="utf-8")
    ranked = rank(results)
    failed = [r for r in results if r.error]
    summary = [
        f"{r.finding.severity.value:<6} {r.where}: {r.finding.problem[:110]}"
        for r in ranked[:_SUMMARY_TOP]
    ]
    return [
        *summary,
        "---",
        f"llm review: {len(parts)} parts, {sum(r.calls for r in results)} calls, "
        f"{len(ranked)} findings kept, {sum(len(r.dropped) for r in results)} dropped, "
        f"{len(failed)} parts not reviewed",
        f"report: {out}",
    ]
