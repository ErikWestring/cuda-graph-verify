"""Render the coloured name labels the README uses for planted bugs.

GitHub ignores custom colours on inline code, so each name is a small SVG. The names are read from
the README's ``assets/chips/<name>.svg`` links: add a link there, then run this.

Usage: python utils/render_chips_svg.py [--readme README.md] [--out-dir assets/chips]
"""

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

__all__ = ["main"]

_LINK = re.compile(r"assets/chips/(\w+)\.svg")
_CHAR_W, _PAD, _HEIGHT = 8, 9, 24
_FILL, _BORDER, _TEXT = "#ddf4ff", "#54aeff", "#0550ae"


def _chip(name: str) -> str:
    text_width = len(name) * _CHAR_W
    width = text_width + 2 * _PAD
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{_HEIGHT}">\n'
        f'<rect x="0.75" y="0.75" width="{width - 1.5}" height="{_HEIGHT - 1.5}" rx="6" '
        f'fill="{_FILL}" stroke="{_BORDER}" stroke-width="1.5"/>\n'
        f'<text x="{_PAD}" y="16.5" font-family="ui-monospace, Menlo, Consolas, monospace" '
        f'font-size="13" font-weight="600" fill="{_TEXT}" textLength="{text_width}" '
        f'lengthAdjust="spacingAndGlyphs">{name}</text>\n</svg>\n'
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Write one SVG per linked name; return 0."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    _ = parser.add_argument("--readme", type=Path, default=Path("README.md"))
    _ = parser.add_argument("--out-dir", type=Path, default=Path("assets/chips"))
    args = parser.parse_args(argv)
    readme: Path = args.readme
    out_dir: Path = args.out_dir
    names = sorted(set(_LINK.findall(readme.read_text(encoding="utf-8"))))
    if not names:
        raise ValueError(f"no assets/chips/<name>.svg links in {readme}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        _ = (out_dir / f"{name}.svg").write_text(_chip(name), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
