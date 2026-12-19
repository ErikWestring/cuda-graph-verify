"""Review criteria, scoring rubric, prompt text and the reply schema for the optional LLM review."""

from __future__ import annotations

import json
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = [
    "CRITERIA",
    "RETRY_PROMPT",
    "SYSTEM_PROMPT",
    "Criterion",
    "Finding",
    "Review",
    "Severity",
    "user_prompt",
]


class Criterion(StrEnum):
    FIRST_IMPRESSION = "first_impression"
    PITCH_CLARITY = "pitch_clarity"
    TONE = "tone"
    POLISH = "polish"
    JARGON = "jargon"
    UNSUPPORTED_CLAIMS = "unsupported_claims"
    STRUCTURE = "structure"
    SCANNABILITY = "scannability"
    AMATEUR_TELLS = "amateur_tells"
    CONSISTENCY = "consistency"


class Severity(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


CRITERIA: dict[Criterion, str] = {
    Criterion.FIRST_IMPRESSION: "Within ten seconds, does a visitor know what this is, who it is for and why it matters?",
    Criterion.PITCH_CLARITY: "Is the value stated concretely (input, what it does, output), not as a vague promise?",
    Criterion.TONE: "Neutral, confident and factual. No hype, no apologies, no 'best/fastest/leading' claims, no internal process or status talk (tasks, reviews, sessions, plans, WIP, 'not yet'), no dates.",
    Criterion.POLISH: "Grammar, spelling, punctuation, capitalisation and formatting are clean.",
    Criterion.JARGON: "Terms and abbreviations the stated reader may not know are explained or linked at first use.",
    Criterion.UNSUPPORTED_CLAIMS: "Claims about quality, accuracy, speed or correctness come with a number, a link or other evidence nearby.",
    Criterion.STRUCTURE: "Order is logical, headings match their content, nothing important is buried.",
    Criterion.SCANNABILITY: "Short paragraphs, lists or tables where they help; key facts are findable at a glance.",
    Criterion.AMATEUR_TELLS: "No placeholders, template leftovers, personal notes, debugging output, broken-looking examples, excessive caveats or apologies.",
    Criterion.CONSISTENCY: "Names, units, numbers and terms are the same throughout; nothing contradicts itself.",
}

_SCORE_MIN = 1
_SCORE_MAX = 5
_RUBRIC = """\
5 = publish as is
4 = minor nits only
3 = issues a careful reader notices
2 = hurts credibility
1 = blocks publication"""

SYSTEM_PROMPT = """\
You are a senior open-source maintainer and technical editor. You review a public GitHub \
repository the day before it is announced, reading it the way a skeptical first-time visitor \
does: an engineer deciding whether to install it, a researcher deciding whether to trust its \
numbers, a hiring manager judging its author. You are strict, specific and fair. You report \
only problems worth fixing, never praise, and never invent text that is not in front of you. \
You answer with one JSON object and nothing else."""

RETRY_PROMPT = """\
Your reply could not be used: {error}
Reply again with only the JSON object described above. Every quote must be copied character \
for character from the TEXT."""


class Finding(BaseModel):
    model_config = ConfigDict(extra="ignore")

    criterion: Criterion
    severity: Severity
    quote: str = Field(min_length=4, max_length=400)
    problem: str = Field(min_length=4, max_length=600)
    fix: str = Field(min_length=4, max_length=600)


class Review(BaseModel):
    model_config = ConfigDict(extra="ignore")

    scores: dict[Criterion, int]
    findings: list[Finding] = Field(max_length=12)

    @field_validator("scores")
    @classmethod
    def _all_scored(cls, scores: dict[Criterion, int]) -> dict[Criterion, int]:
        missing = [c.value for c in Criterion if c not in scores]
        if missing:
            raise ValueError(f"scores missing for: {', '.join(missing)}")
        bad = {c.value: s for c, s in scores.items() if not _SCORE_MIN <= s <= _SCORE_MAX}
        if bad:
            raise ValueError(f"scores must be integers 1-5, got {bad}")
        return scores


_SHAPE = {
    "scores": {c.value: "<integer 1-5>" for c in Criterion},
    "findings": [
        {
            "criterion": "<one of the criterion keys>",
            "severity": "high | medium | low",
            "quote": "<exact text copied from TEXT, 3 to 25 words>",
            "problem": "<what is wrong and why a reader cares, one sentence>",
            "fix": "<the concrete replacement text or action, one sentence>",
        }
    ],
}


def user_prompt(project: str, part: str, role: str, text: str) -> str:
    """The review request for one part of the repository."""
    criteria = "\n".join(f"- {c.value}: {d}" for c, d in CRITERIA.items())
    return f"""\
Project: {project}
Part under review: {part}
What this part is for: {role}

Score the TEXT on every criterion with this rubric:
{_RUBRIC}

Criteria:
{criteria}

Rules for findings:
1. At most 8 findings, the most damaging first. Report nothing for a criterion that scores 5.
2. "quote" is a contiguous span copied character for character from the TEXT, 3 to 25 words. \
Never paraphrase, never join pieces, never quote these instructions.
3. "fix" gives the exact replacement wording or a specific action, not advice like "clarify".
4. Judge the TEXT for its stated purpose. Terse command-line help or code samples are fine; \
technical terms the stated reader knows are fine.
5. "high" = a visitor would doubt the project; "medium" = a careful reader notices; "low" = nit.

Answer with exactly this JSON shape:
{json.dumps(_SHAPE, indent=2)}

TEXT:
<<<
{text}
>>>"""
