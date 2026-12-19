"""commit-msg hook: the publish gate's commit rules, applied to one message before it lands.

Usage: ``check_commit_msg.py <message-file>``; exit 1 lists every violated rule.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from publish_check_rules import patterns as pat

_SUBJECT = re.compile(pat.COMMIT_SUBJECT)
_FORBIDDEN = {
    "tool credit": (pat.COMMIT_CLAUDE,),
    "Co-Authored-By trailer": (pat.COMMIT_COAUTHOR,),
    "session wording": (pat.COMMIT_SESSION,),
    "copyright notice": (pat.COMMIT_COPYRIGHT,),
    "task or spec ids": (*pat.SPEC_ID, *pat.TASK_ID, *pat.TASK_TAG),
    "dates or timestamps": (pat.DATE_ISO, pat.DATE_MONTH, *pat.TIMESTAMPS),
}


def violations(message: str) -> list[str]:
    """Every rule the message breaks; empty when it may land."""
    lines = [ln for ln in message.splitlines() if not ln.startswith("#")]
    subject = lines[0] if lines else ""
    found: list[str] = []
    if not _SUBJECT.match(subject):
        found.append(f"subject is not a Conventional Commit: {subject[:60]!r}")
    elif len(subject) > pat.COMMIT_SUBJECT_MAX_LEN:
        found.append(f"subject is {len(subject)} characters, max {pat.COMMIT_SUBJECT_MAX_LEN}")
    text = "\n".join(lines)
    found.extend(
        f"message contains {summary}"
        for summary, regexes in _FORBIDDEN.items()
        if any(re.search(rx, text) for rx in regexes)
    )
    return found


def main(argv: list[str]) -> int:
    """Check the message file named by ``argv[1]``."""
    if len(argv) != 2:
        print("usage: check_commit_msg.py <message-file>", file=sys.stderr)
        return 2
    found = violations(Path(argv[1]).read_text(encoding="utf-8"))
    for line in found:
        print(f"commit-msg: {line}", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
