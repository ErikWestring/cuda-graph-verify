"""Optional LLM review of the visitor-facing text through an OpenAI-compatible server.

Never part of the gate: it reads, scores and reports, and the run fails only when the server
cannot be reached. Every finding must quote the reviewed text; findings whose quote does not occur
in it are dropped, because a small model invents quotes.
"""

from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import httpx
from pydantic import BaseModel, Field

from publish_check_rules.llm_parts import Part
from publish_check_rules.llm_prompts import (
    RETRY_PROMPT,
    SYSTEM_PROMPT,
    Finding,
    Review,
    user_prompt,
)
from publish_check_rules.model import PublishCheckError

__all__ = [
    "MAX_ATTEMPTS",
    "MAX_CALLS",
    "MAX_PARALLEL",
    "Budget",
    "PartResult",
    "probe_model",
    "quote_line",
    "review_parts",
]

MAX_CALLS = 50
MAX_PARALLEL = 10
MAX_ATTEMPTS = 2
_TEMPERATURE = 0.2
_MAX_TOKENS = 4096
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|\u2026)\s*")
_MIN_FRAGMENT_CHARS = 8
_TRANSLATE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "*": "",
        "`": "",
    }
)


class _Model(BaseModel):
    id: str


class _Models(BaseModel):
    data: list[_Model]


class _Message(BaseModel):
    content: str | None = None


class _Choice(BaseModel):
    message: _Message


class _Completion(BaseModel):
    choices: list[_Choice] = Field(min_length=1)


class Budget:
    """Thread-safe call counter: `take` succeeds at most `limit` times."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        with self._lock:
            if self.used >= self.limit:
                return False
            self.used += 1
            return True


@dataclass
class PartResult:
    part: Part
    review: Review | None = None
    kept: list[Finding] = field(default_factory=list)
    dropped: list[Finding] = field(default_factory=list)
    error: str = ""
    calls: int = 0


def probe_model(client: httpx.Client, model: str) -> str:
    """The model to use; raises a clear error when the server is down or serves no model."""
    try:
        response = client.get("/v1/models")
        response.raise_for_status()
        served = _Models.model_validate(response.json())
    except (httpx.HTTPError, ValueError) as exc:
        raise PublishCheckError(
            f"LLM server at {client.base_url} is not usable ({exc}); start an OpenAI-compatible "
            "server there or pass --llm-url"
        ) from exc
    ids = [m.id for m in served.data]
    if not ids:
        raise PublishCheckError(f"LLM server at {client.base_url} serves no model")
    if model and model not in ids:
        raise PublishCheckError(f"model {model} not served at {client.base_url}; served: {ids}")
    return model or ids[0]


def _normalise(text: str) -> str:
    return " ".join(text.translate(_TRANSLATE).split()).lower()


def _quote_occurs(quote: str, text: str) -> bool:
    """True when every ellipsis-separated fragment of the quote occurs in order in the text."""
    haystack = _normalise(text)
    fragments = [_normalise(f) for f in _ELLIPSIS.split(quote.strip().strip("\"'"))]
    fragments = [f for f in fragments if f]
    if not fragments or sum(len(f) for f in fragments) < _MIN_FRAGMENT_CHARS:
        return False
    position = 0
    for fragment in fragments:
        found = haystack.find(fragment, position)
        if found < 0:
            return False
        position = found + len(fragment)
    return True


def quote_line(part: Part, quote: str) -> int:
    """Line in the part's file where the quote's first fragment starts (0 if not located)."""
    first = _normalise(_ELLIPSIS.split(quote.strip().strip("\"'"))[0])
    for offset, line in enumerate(part.text.splitlines()):
        if first[: _MIN_FRAGMENT_CHARS * 3] in _normalise(line):
            return part.first_line + offset if part.path else 0
    return 0


def _parse(content: str) -> Review:
    body = _THINK.sub("", content)
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    return Review.model_validate(json.loads(body[start : end + 1]))


def _complete(client: httpx.Client, model: str, messages: list[dict[str, str]]) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": _TEMPERATURE,
        "max_tokens": _MAX_TOKENS,
        "response_format": {"type": "json_object"},
    }
    response = client.post("/v1/chat/completions", json=payload)
    response.raise_for_status()
    content = _Completion.model_validate(response.json()).choices[0].message.content
    if not content:
        raise ValueError("empty reply")
    return content


@dataclass(frozen=True)
class _Job:
    client: httpx.Client
    model: str
    project: str
    budget: Budget


def _review_one(job: _Job, part: Part) -> PartResult:
    result = PartResult(part)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(job.project, part.label, part.role, part.text)},
    ]
    for _ in range(MAX_ATTEMPTS):
        content = ""
        if not job.budget.take():
            result.error = result.error or "call budget spent"
            return result
        result.calls += 1
        try:
            content = _complete(job.client, job.model, messages)
            result.review = _parse(content)
        except httpx.HTTPError as exc:
            result.error = f"request failed: {exc}"
            return result
        except ValueError as exc:  # also pydantic's ValidationError and JSONDecodeError
            result.error = f"malformed reply: {str(exc)[:300]}"
            messages = [
                *messages[:2],
                {"role": "assistant", "content": content[:4000]},
                {"role": "user", "content": RETRY_PROMPT.format(error=str(exc)[:300])},
            ]
            continue
        result.error = ""
        result.kept = [f for f in result.review.findings if _quote_occurs(f.quote, part.text)]
        result.dropped = [f for f in result.review.findings if f not in result.kept]
        return result
    return result


def review_parts(
    client: httpx.Client, model: str, project: str, parts: list[Part]
) -> list[PartResult]:
    """Review every part, at most MAX_PARALLEL at once and MAX_CALLS calls in total."""
    job = _Job(client, model, project, Budget(MAX_CALLS))
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        return list(pool.map(lambda p: _review_one(job, p), parts))
