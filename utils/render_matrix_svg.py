"""Render the S4 pair matrix of a matrix run as an SVG: green cells pass, red cells fail.

Reads ``<run-dir>/report.md`` (written by ``utils/run_matrix.py``) and writes the SVG, by
default ``docs/img/trainer_matrix.svg`` (the image the README shows).

Usage: python utils/render_matrix_svg.py <run-dir> [--out docs/img/trainer_matrix.svg]
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

__all__ = ["main"]

_LANES: tuple[str, ...] = ("cpu", "eager_gpu", "cudagraph", "vectorized")
_CELL_W, _CELL_H, _HEAD_W, _HEAD_H, _LIMIT = 118, 46, 118, 56, 1.0
_PASS, _FAIL, _NONE = "#2da44e", "#cf222e", "#d0d7de"


def _ratios(report: str) -> dict[tuple[str, str], float]:
    """The ``(row lane, column lane) -> err/bound`` cells of the report's pair matrix."""
    block = report.split("## S4 pair matrix", 1)[1]
    table = [line.split("|")[1:-1] for line in block.splitlines() if line.startswith("| ")]
    columns = [c.strip() for c in table[0][1:]]
    return {
        (row[0].strip(), col): float(cell.split()[-1])
        for row in table[2:]
        for col, cell in zip(columns, row[1:], strict=True)
        if cell.strip() != "-"
    }


def _cell(x: int, y: int, ratio: float | None) -> str:
    fill = _NONE if ratio is None else (_PASS if ratio <= _LIMIT else _FAIL)
    label = "-" if ratio is None else f"{ratio:.3g}"
    return (
        f'<rect x="{x}" y="{y}" width="{_CELL_W - 4}" height="{_CELL_H - 4}" rx="6" fill="{fill}"/>'
        f'<text x="{x + (_CELL_W - 4) // 2}" y="{y + 28}" text-anchor="middle" fill="#fff" '
        f'font-size="16" font-weight="600">{label}</text>'
    )


def _svg(ratios: dict[tuple[str, str], float]) -> str:
    width, height = _HEAD_W + _CELL_W * len(_LANES), _HEAD_H + _CELL_H * len(_LANES) + 34
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        'font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
    ]
    for i, lane in enumerate(_LANES):
        cx = _HEAD_W + i * _CELL_W + (_CELL_W - 4) // 2
        parts.append(f'<text x="{cx}" y="34" text-anchor="middle" font-size="14">{lane}</text>')
        parts.append(
            f'<text x="{_HEAD_W - 10}" y="{_HEAD_H + i * _CELL_H + 28}" text-anchor="end" '
            f'font-size="14">{lane}</text>'
        )
        for j, col in enumerate(_LANES):
            parts.append(
                _cell(_HEAD_W + j * _CELL_W, _HEAD_H + i * _CELL_H, ratios.get((lane, col)))
            )
    parts.append(
        f'<text x="{width // 2}" y="{height - 10}" text-anchor="middle" font-size="12" '
        'fill="#57606a">one-step err / derived bound, row trainer vs column trainer; green passes at 1.0 or less</text>'
    )
    return "\n".join([*parts, "</svg>", ""])


def main(argv: Sequence[str] | None = None) -> int:
    """Write the SVG for ``run_dir``; return 0."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("docs/img/trainer_matrix.svg"))
    args = parser.parse_args(argv)
    report = (args.run_dir / "report.md").read_text(encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(_svg(_ratios(report)), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
