"""Render the one-step result as a ladder SVG for the README.

``assets/one_step.svg``: the four trainers from the CPU reference downward; each arrow carries
err / derived bound against the trainer above, read from the pair matrix of
``results/s4_pair_matrix/report.md``, on a gauge whose limit is 1.0.

Usage: python utils/render_bars_svg.py [--results results] [--out-dir assets]
"""

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

__all__ = ["main"]

_PAIRS: tuple[tuple[str, str], ...] = (
    ("eager_gpu", "cpu"),
    ("cudagraph", "eager_gpu"),
    ("vectorized", "cudagraph"),
)
# (title, subtitle, fill, border, text colour), top to bottom; greens deepen with each step
_NODES: tuple[tuple[str, str, str, str, str], ...] = (
    ("CPU", "the trusted reference", "#f6f8fa", "#57606a", "#24292f"),
    ("eager GPU", "same math, on the GPU", "#dafbe1", "#2da44e", "#24292f"),
    ("CUDA graph", "the step recorded and replayed", "#aceebb", "#1a7f37", "#24292f"),
    ("32 models at once", "vectorized in one graph", "#1a7f37", "#116329", "#ffffff"),
)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_WIDTH, _TOP, _NODE_W, _NODE_H, _GAP = 720, 46, 300, 56, 76
_NODE_X, _GAUGE_X, _GAUGE_W = 40, 400, 260
_GREEN, _RED, _GREY, _TEXT = "#2da44e", "#cf222e", "#57606a", "#24292f"


def _matrix_rows(report: str) -> dict[str, list[str]]:
    """The pair matrix as ``{row lane: [cell per column lane]}``."""
    block = report.split("## S4 pair matrix", 1)[1]
    rows = [line.split("|")[1:-1] for line in block.splitlines() if line.startswith("| ")]
    return {r[0].strip(): [c.strip() for c in r[1:]] for r in rows[2:]}


def read_pairs(report: str) -> list[float]:
    """err/bound for each neighbouring pair of ``_PAIRS``."""
    matrix = _matrix_rows(report)
    columns = ("cpu", "eager_gpu", "cudagraph", "vectorized")
    out: list[float] = []
    for row, col in _PAIRS:
        match = _NUMBER.search(matrix[row][columns.index(col)])
        if match is None:
            raise ValueError(f"no number for {row} vs {col} in the pair matrix")
        out.append(float(match.group()))
    return out


def _text(x: float, y: float, body: str, size: int, fill: str, extra: str = "") -> str:
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" {extra}>{body}</text>'


def _node(index: int) -> str:
    title, subtitle, fill, border, colour = _NODES[index]
    y, mid = _TOP + index * (_NODE_H + _GAP), _NODE_X + _NODE_W / 2
    centred = 'text-anchor="middle"'
    return (
        f'<rect x="{_NODE_X}" y="{y}" width="{_NODE_W}" height="{_NODE_H}" rx="10" '
        f'fill="{fill}" stroke="{border}" stroke-width="2"/>'
        + _text(mid, y + 25, title, 18, colour, f'{centred} font-weight="700"')
        + _text(mid, y + 45, subtitle, 13, colour, centred)
    )


def _step(index: int, value: float) -> str:
    """The down arrow into node ``index + 1`` and the gauge of its check."""
    y, mid = _TOP + index * (_NODE_H + _GAP) + _NODE_H, _NODE_X + _NODE_W / 2
    tip, bar_y = y + _GAP - 4, y + 34
    limit_x = _GAUGE_X + _GAUGE_W
    passed = value <= 1.0
    verdict = "matches the step above" if passed else "differs from the step above"
    colour = _GREEN if passed else _RED
    mark = "l5 5l9 -11" if passed else "l11 -11m-11 0l11 11"
    return (
        f'<path d="M{mid - 9} {y + 8}h18v{tip - y - 30}h12L{mid} {tip}L{mid - 21} {tip - 22}h12z" '
        f'fill="{_GREEN}"/>'
        f'<line x1="{mid + 22}" y1="{bar_y + 6}" x2="{_GAUGE_X - 14}" y2="{bar_y + 6}" '
        f'stroke="{_GREY}" stroke-width="1.5" stroke-dasharray="3 4"/>'
        f'<path d="M{_GAUGE_X} {y + 19}{mark}" fill="none" stroke="{colour}" stroke-width="3"/>'
        + _text(_GAUGE_X + 22, y + 24, verdict, 15, colour, 'font-weight="700"')
        + f'<rect x="{_GAUGE_X}" y="{bar_y}" width="{_GAUGE_W}" height="12" rx="6" fill="#eaeef2"/>'
        f'<rect x="{_GAUGE_X}" y="{bar_y}" width="{max(4.0, _GAUGE_W * min(value, 1.0)):.1f}" '
        f'height="12" rx="6" fill="{colour}"/>'
        f'<line x1="{limit_x}" y1="{bar_y - 5}" x2="{limit_x}" y2="{bar_y + 17}" '
        f'stroke="{_RED}" stroke-width="3"/>'
        + _text(_GAUGE_X, bar_y + 29, f"error: {value:g} of the allowed limit", 13, _GREY)
        + _text(limit_x, bar_y + 29, "limit 1.0", 12, _RED, 'text-anchor="end"')
    )


def _ladder(values: list[float]) -> str:
    height = _TOP + len(_NODES) * _NODE_H + len(values) * _GAP + 12
    title = "Each step is checked against the one above it"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_WIDTH}" height="{height}" '
        'font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{_WIDTH}" height="{height}" fill="#fff"/>',
        _text(_NODE_X, 26, title, 17, _TEXT, 'font-weight="700"'),
        *(_step(i, value) for i, value in enumerate(values)),
        *(_node(i) for i in range(len(_NODES))),
    ]
    return "\n".join([*parts, "</svg>", ""])


def main(argv: Sequence[str] | None = None) -> int:
    """Write the SVG; return 0."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    _ = parser.add_argument("--results", type=Path, default=Path("results"))
    _ = parser.add_argument("--out-dir", type=Path, default=Path("assets"))
    args = parser.parse_args(argv)
    results: Path = args.results
    out_dir: Path = args.out_dir
    pairs = read_pairs((results / "s4_pair_matrix" / "report.md").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "one_step.svg").write_text(_ladder(pairs), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
