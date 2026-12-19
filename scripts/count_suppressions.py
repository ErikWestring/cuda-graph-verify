"""Count lint, type and semgrep suppression comments under src/.

Only real comment tokens count, so a pattern inside a string or docstring is ignored. Pinned
``_src_*.py`` excerpts are reported apart because they keep the source project's bytes. Exit 1 when
any lint, type, formatter or security suppression sits in code this repo wrote. For the ``src`` root it
also reads ``pyproject.toml``: any ruff ignore or switched-off
pyright rule beyond the reasoned allowlist below fails too.

Usage: python scripts/count_suppressions.py [ROOT]
"""

import io
import re
import sys
import tokenize
import tomllib
from collections import Counter
from pathlib import Path

__all__ = ["config_suppressions", "main"]

_KINDS = {
    "nosemgrep": re.compile(r"\bnosemgrep\b"),
    "noqa": re.compile(r"\bnoqa\b"),
    "type: ignore": re.compile(r"\btype:\s*ignore\b"),
    "pyright: ignore": re.compile(r"\bpyright:\s*ignore\b"),
    "pyright: basic/off": re.compile(r"\bpyright:\s*(basic|strict|off)\b"),
    "pragma: no cover": re.compile(r"\bpragma:\s*no cover\b"),
    "fmt: off/skip": re.compile(r"\bfmt:\s*(off|skip)\b"),
    "nosec": re.compile(r"\bnosec\b"),
}

# Formatter pragmas change layout, not checks: counted and printed, never a failure.
_REPORT_ONLY: frozenset[str] = frozenset()

# The config-level suppressions with a reason in pyproject.toml; any other one under src/ fails.
_ALLOWED_GLOBAL = frozenset({"D203", "D213", "S603"})
_ALLOWED_SRC_FILES = {
    "src/cgeval/adapters/env.py": frozenset({"S607"}),
    "src/cgeval/adapters/source_excerpts.py": frozenset({"S607"}),
}
_ALLOWED_PYRIGHT_OFF = frozenset({"reportMissingTypeStubs"})


def _comments(path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return [tok.string for tok in tokens if tok.type == tokenize.COMMENT]


def _count(paths: list[Path]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for path in paths:
        for comment in _comments(path):
            counts.update(kind for kind, pattern in _KINDS.items() if pattern.search(comment))
    return counts


def _report(label: str, counts: Counter[str], n_files: int) -> None:
    print(f"{label} ({n_files} files): total {sum(counts.values())}")
    for kind in _KINDS:
        print(f"  {kind:<20}{counts[kind]}")


def config_suppressions(pyproject: Path) -> list[str]:
    """Ruff ignores and pyright rules switched off in ``pyproject`` beyond the allowlists."""
    config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    lint = config.get("tool", {}).get("ruff", {}).get("lint", {})
    found = [f"ruff ignore {c}" for c in lint.get("ignore", []) if c not in _ALLOWED_GLOBAL]
    for pattern, codes in lint.get("per-file-ignores", {}).items():
        if not pattern.startswith("src"):
            continue
        allowed = _ALLOWED_SRC_FILES.get(pattern, frozenset())
        found += [f"ruff per-file {pattern} {c}" for c in codes if c not in allowed]
    pyright = config.get("tool", {}).get("basedpyright", {})
    found += [
        f"pyright {key} = {value}"
        for key, value in pyright.items()
        if key.startswith("report") and value in (False, "none") and key not in _ALLOWED_PYRIGHT_OFF
    ]
    return found


def main(argv: list[str]) -> int:
    root = Path(argv[1] if len(argv) > 1 else "src")
    if not root.is_dir():
        raise SystemExit(f"not a directory: {root}")
    if root.name == "src" and (config_hits := config_suppressions(root.parent / "pyproject.toml")):
        print("config suppressions outside the allowlist:\n  " + "\n  ".join(config_hits))
        return 1
    files = sorted(root.rglob("*.py"))
    pinned = [p for p in files if p.name.startswith("_src_")]
    own = [p for p in files if not p.name.startswith("_src_")]
    own_counts, pinned_counts = _count(own), _count(pinned)
    _report("own code", own_counts, len(own))
    _report("pinned _src_ excerpts", pinned_counts, len(pinned))
    blocking = sum(n for kind, n in own_counts.items() if kind not in _REPORT_ONLY)
    return 1 if blocking else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
