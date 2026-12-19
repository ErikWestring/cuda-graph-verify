"""Commit rules: subject format, forbidden trailers and wording, author and committer emails."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from functools import partial

from publish_check_rules import patterns as pat
from publish_check_rules.context import Context
from publish_check_rules.engine import compile_all
from publish_check_rules.gitio import Commit
from publish_check_rules.model import Check, Hit, Scan

__all__ = ["checks"]

_SUBJECT = re.compile(pat.COMMIT_SUBJECT)
_SHORT = 8


def _hit(commit: Commit, rule: str, text: str) -> Hit:
    return Hit("commit", 0, rule, text, ref=commit.sha[:_SHORT])


def _message(commit: Commit) -> str:
    return f"{commit.subject}\n{commit.body}"


def scan_subject_format(ctx: Context) -> Scan:
    hits = []
    for c in ctx.commits:
        if not _SUBJECT.match(c.subject):
            hits.append(
                _hit(c, "COMMIT-SUBJECT-FORMAT", f"not a Conventional Commit: {c.subject[:60]}")
            )
        elif len(c.subject) > pat.COMMIT_SUBJECT_MAX_LEN:
            hits.append(_hit(c, "COMMIT-SUBJECT-FORMAT", f"subject is {len(c.subject)} characters"))
    return Scan(len(ctx.commits), tuple(hits))


def scan_subject_duplicates(ctx: Context) -> Scan:
    counts = Counter(c.subject for c in ctx.commits)
    hits = [
        _hit(c, "COMMIT-SUBJECT-DUP", f"duplicate subject: {c.subject[:60]}")
        for c in ctx.commits
        if counts[c.subject] > 1
    ]
    return Scan(len(ctx.commits), tuple(hits))


def scan_message(
    ctx: Context,
    rule: str,
    patterns: tuple[re.Pattern[str], ...],
    accept: Callable[[str], bool] | None = None,
) -> Scan:
    hits = []
    for c in ctx.commits:
        for pattern in patterns:
            for m in pattern.finditer(_message(c)):
                if accept is None or accept(m.group(0)):
                    hits.append(_hit(c, rule, f"message contains '{m.group(0).strip()[:40]}'"))
    return Scan(len(ctx.commits), tuple(hits))


def scan_emails(ctx: Context, rule: str, role: str) -> Scan:
    hits = []
    for c in ctx.commits:
        email = c.author_email if role == "author" else c.committer_email
        web_merge = role == "committer" and email == pat.WEB_FLOW_COMMITTER
        if not (web_merge or email.endswith(pat.NOREPLY_SUFFIX)):
            hits.append(_hit(c, rule, f"{role} email is not the noreply form: {email}"))
    return Scan(len(ctx.commits), tuple(hits))


def _message_check(
    rule: str,
    summary: str,
    regexes: tuple[str, ...],
    flags: int = 0,
    accept: Callable[[str], bool] | None = None,
) -> Check:
    compiled = compile_all(regexes, flags)
    return Check(
        rule, "commits", summary, partial(scan_message, rule=rule, patterns=compiled, accept=accept)
    )


def _not_noreply(address: str) -> bool:
    return "@" not in address or not address.endswith(pat.NOREPLY_SUFFIX)


def checks() -> tuple[Check, ...]:
    ids = (*pat.SPEC_ID, *pat.TASK_ID, *pat.TASK_TAG)
    dates = (pat.DATE_ISO, pat.DATE_MONTH, *pat.TIMESTAMPS)
    private = (pat.EMAIL, *pat.HOME_UNIX, *pat.HOME_WINDOWS, *pat.PRIVATE_IP)
    return (
        Check(
            "COMMIT-SUBJECT-FORMAT", "commits", "Conventional Commit subject", scan_subject_format
        ),
        Check("COMMIT-SUBJECT-DUP", "commits", "duplicate subjects", scan_subject_duplicates),
        _message_check("COMMIT-BODY-CLAUDE", "tool credit", (pat.COMMIT_CLAUDE,)),
        _message_check("COMMIT-BODY-COAUTHOR", "Co-Authored-By trailer", (pat.COMMIT_COAUTHOR,)),
        _message_check("COMMIT-BODY-SESSION", "session wording", (pat.COMMIT_SESSION,)),
        _message_check("COMMIT-BODY-COPYRIGHT", "copyright notice", (pat.COMMIT_COPYRIGHT,)),
        _message_check("COMMIT-BODY-TASK-ID", "task or spec ids", ids),
        _message_check("COMMIT-MSG-DATE", "dates or timestamps", dates),
        _message_check("COMMIT-MSG-PRIVATE", "email, path or IP", private, accept=_not_noreply),
        Check(
            "COMMIT-AUTHOR-EMAIL",
            "commits",
            "author email is noreply",
            partial(scan_emails, rule="COMMIT-AUTHOR-EMAIL", role="author"),
        ),
        Check(
            "COMMIT-COMMITTER-EMAIL",
            "commits",
            "committer email is noreply",
            partial(scan_emails, rule="COMMIT-COMMITTER-EMAIL", role="committer"),
        ),
    )
