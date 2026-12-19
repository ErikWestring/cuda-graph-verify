"""Summarize the milestone CSV of a ``run_vec_seeds.py`` run into a markdown report.

Reports how many seeds memorized and grokked, the mean and median grok step over the grokked
seeds, and the median memorization step over the memorized seeds. A seed that never reached a
milestone is left out of that milestone's statistics and counted as missing.

Usage: python utils/summarize_seeds.py CSV [CSV ...] [--out-dir results/seeds]
Writes <out-dir>/seed_summary_<run directory name>.md for each CSV, without the run's
trailing timestamp (a name ending in _YYYYMMDDTHHMMSS).
"""

import argparse
import csv
import math
import re
import statistics
from collections.abc import Sequence
from pathlib import Path

__all__ = ["main", "summarize"]

_TIMESTAMP_SUFFIX = re.compile(r"_\d{8}T\d{6}$")


def _steps(rows: list[dict[str, str]], column: str) -> list[int]:
    """The steps of ``column`` over the seeds that reached it (an empty cell means never)."""
    return [int(row[column]) for row in rows if row[column] != ""]


def _stats(steps: list[int], n_seeds: int) -> str:
    if not steps:
        return f"0 of {n_seeds} seeds reached it"
    return (
        f"{len(steps)} of {n_seeds} seeds; mean {statistics.fmean(steps):.1f}, "
        f"median {statistics.median(steps):.1f}, min {min(steps)}, max {max(steps)}"
    )


def summarize(csv_path: Path) -> str:
    """Markdown summary of one run's milestone CSV."""
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{csv_path}: no seed rows")
    n_seeds = len(rows)
    grok, memo = _steps(rows, "grok_step"), _steps(rows, "memorization_step")
    return (
        f"# Seed run summary: {csv_path.stem}\n\n"
        f"Source: `{csv_path}`. Seeds {rows[0]['seed']} to {rows[-1]['seed']} ({n_seeds} seeds).\n\n"
        f"- Memorization step: {_stats(memo, n_seeds)}\n"
        f"- Grok step: {_stats(grok, n_seeds)}\n\n"
        f"Steps are read on the metric grid (every {math.gcd(*memo, *grok)} steps here), so seeds "
        "that reach a milestone inside one grid window report the same step; identical values "
        "mean the same window, not the same instant.\n"
        "The source CSV is written by `utils/run_vec_seeds.py` under the git-ignored `runs/`; "
        "rerun it to reproduce this summary.\n"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Write one report per CSV; return 0."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("csvs", type=Path, nargs="+")
    parser.add_argument("--out-dir", type=Path, default=Path("results/seeds"))
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for csv_path in args.csvs:
        run_name = _TIMESTAMP_SUFFIX.sub("", csv_path.parent.name)
        out = args.out_dir / f"seed_summary_{run_name}.md"
        out.write_text(summarize(csv_path), encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
