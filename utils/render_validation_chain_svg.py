"""Render the validation chain as an SVG: four trainers, each validated against the trainers before it.

Writes ``docs/img/validation_chain.svg`` (the picture the README shows above the matrix).

Usage: python utils/render_validation_chain_svg.py [--out docs/img/validation_chain.svg]
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

__all__ = ["main"]

_LANES: tuple[tuple[str, str], ...] = (
    ("CPU", "the oracle"),
    ("GPU eager", "same math, GPU"),
    ("CUDA graph", "captured step"),
    ("Vectorized", "many seeds, one graph"),
)
_BOX_W, _BOX_H, _GAP, _LEFT, _TOP = 150, 62, 50, 30, 24
_PITCH = _BOX_W + _GAP
_ARC_STEP = 34
_ORACLE, _LANE, _ARC = "#0969da", "#2da44e", "#8c959f"


def _center_x(index: int) -> int:
    return _LEFT + index * _PITCH + _BOX_W // 2


def _box(index: int) -> str:
    name, note = _LANES[index]
    x = _LEFT + index * _PITCH
    fill = _ORACLE if index == 0 else _LANE
    cx = _center_x(index)
    return (
        f'<rect x="{x}" y="{_TOP}" width="{_BOX_W}" height="{_BOX_H}" rx="10" fill="{fill}"/>'
        f'<text x="{cx}" y="{_TOP + 28}" text-anchor="middle" fill="#fff" font-size="17" '
        f'font-weight="700">{name}</text>'
        f'<text x="{cx}" y="{_TOP + 48}" text-anchor="middle" fill="#fff" font-size="12">'
        f"{note}</text>"
    )


def _arc(later: int, earlier: int) -> str:
    """A curve from a trainer back to an earlier trainer it is validated against, arrow at the earlier."""
    y = _TOP + _BOX_H
    depth = y + (later - earlier) * _ARC_STEP
    x1, x2 = _center_x(later), _center_x(earlier)
    return (
        f'<path d="M {x1} {y} C {x1} {depth}, {x2} {depth}, {x2} {y + 4}" fill="none" '
        f'stroke="{_ARC}" stroke-width="2" marker-end="url(#head)"/>'
    )


def _svg() -> str:
    width = _LEFT * 2 + _PITCH * len(_LANES) - _GAP
    height = _TOP + _BOX_H + (len(_LANES) - 1) * _ARC_STEP + 58
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        'font-family="Helvetica, Arial, sans-serif">',
        '<defs><marker id="head" markerWidth="8" markerHeight="8" refX="6" refY="4" '
        f'orient="auto"><path d="M 0 0 L 8 4 L 0 8 z" fill="{_ARC}"/></marker></defs>',
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
        *(_box(i) for i in range(len(_LANES))),
        *(_arc(j, i) for j in range(1, len(_LANES)) for i in range(j)),
        f'<text x="{width // 2}" y="{height - 14}" text-anchor="middle" font-size="13" '
        f'fill="#57606a">an arrow means: this trainer is validated against that one</text>',
        "</svg>",
        "",
    ]
    return "\n".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the SVG; return 0."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("--out", type=Path, default=Path("docs/img/validation_chain.svg"))
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(_svg(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
