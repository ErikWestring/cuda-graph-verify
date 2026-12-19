"""Full-history rules: blob sizes, once-committed private paths, refs, text leaks in old blobs."""

from __future__ import annotations

import re
from dataclasses import replace
from posixpath import basename

from publish_check_rules import policy
from publish_check_rules.context import Context
from publish_check_rules.engine import history_check
from publish_check_rules.model import Check, Hit, Scan
from publish_check_rules.text import HISTORY_SUFFIXES, TEXT_RULES

__all__ = ["checks"]

_SHORT_SHA_LEN = 8
_ALLOWED_REF = re.compile(
    r"^refs/(?:heads/main|tags/v[^/]+|remotes/[^/]+/(?:main|HEAD|dependabot/.+))$"
)


def scan_blob_size(ctx: Context) -> Scan:
    hits = [
        Hit(
            b.path or "(unnamed)",
            0,
            "HIST-BLOB-MAX",
            f"{b.size_bytes // 1000} KB blob exceeds {policy.MAX_FILE_BYTES // 1000} KB",
            ref=b.sha[:_SHORT_SHA_LEN],
        )
        for b in ctx.blobs
        if b.size_bytes > policy.MAX_FILE_BYTES and basename(b.path) != "uv.lock"
    ]
    return Scan(len(ctx.blobs), tuple(hits))


def scan_private_paths(ctx: Context) -> Scan:
    """Any path ever committed that the tree denylist forbids, even if deleted since."""
    rules = [(rule, re.compile(regex)) for rule, _, regex in policy.DENY_PATHS]
    hits = [
        Hit(path, 0, "HIST-PRIVATE-PATH", f"matches {rule} in history", ref=sha)
        for path, sha in ctx.history_paths.items()
        for rule, compiled in rules
        if compiled.search(path)
    ]
    return Scan(len(ctx.history_paths), tuple(hits))


def scan_refs(ctx: Context) -> Scan:
    hits = [
        Hit(ref, 0, "HIST-REFS", "only main and v* tags may exist")
        for ref in ctx.refs
        if not _ALLOWED_REF.match(ref)
    ]
    return Scan(len(ctx.refs), tuple(hits))


def checks() -> tuple[Check, ...]:
    by_id = {r.rule: r for r in TEXT_RULES}
    text_rules = [by_id[f"TEXT-{s}"] for s in HISTORY_SUFFIXES]
    return (
        Check("HIST-BLOB-MAX", "history", "blob over the size cap in any commit", scan_blob_size),
        Check("HIST-PRIVATE-PATH", "history", "private path ever committed", scan_private_paths),
        Check("HIST-REFS", "history", "refs other than main and v* tags", scan_refs),
        *(history_check(replace(r, rule=r.rule.replace("TEXT-", "HIST-", 1))) for r in text_rules),
    )
