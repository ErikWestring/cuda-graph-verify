"""Paste lines FIRST-LAST of a source file, unchanged, into an excerpt module and record them.

Usage: uv run python scripts/paste_excerpt.py TARGET SOURCE FIRST LAST --source-repo PATH

TARGET is a ``src/cgeval/**/_src_*.py`` module, SOURCE a path inside the source repo. The lines
are read at the commit pinned in ``source_excerpts.toml``, never from the working tree.
"""

import argparse
from pathlib import Path

from cgeval.adapters.source_excerpts import ExcerptRange, paste_excerpt

_REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    """Parse the arguments, paste the excerpt and print its manifest entry."""
    parser = argparse.ArgumentParser(description="Paste source lines into an excerpt module.")
    parser.add_argument("target")
    parser.add_argument("source")
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("--source-repo", type=Path, required=True)
    args = parser.parse_args()
    wanted = ExcerptRange(
        target=str(args.target), source=str(args.source), first=int(args.first), last=int(args.last)
    )
    excerpt = paste_excerpt(Path(args.source_repo), _REPO_ROOT, wanted)
    print(f"{excerpt.target} <- {excerpt.source}:{excerpt.first}-{excerpt.last} {excerpt.sha256}")


if __name__ == "__main__":
    main()
