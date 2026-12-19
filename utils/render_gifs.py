"""Render the README animation from committed results.

``assets/catch_bug.gif``: the recorded output of ``scripts/demo_catch_bug.sh``
(``results/demo/stale_batch.ansi``), line by line in its own colours.

Usage: python utils/render_gifs.py [--results results] [--out-dir assets]
"""

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont, ImageSequence

__all__ = ["main"]

_COLOUR_COUNT = 64
_FONT_PX, _LINE_PX, _PAD_PX, _LINE_MS, _END_MS = 22, 32, 24, 550, 9000
_PAUSE_MS, _INTRO_MS = 1800, 6000
_PAPER, _INK = "#0d1117", "#e6edf3"
_ANSI = {"2": "#8b949e", "31": "#ff7b72", "32": "#56d364", "33": "#e3b341"}


def _shrink(path: Path) -> None:
    """Re-encode with one small palette for all frames, so only changed pixels are stored."""
    with Image.open(path) as gif:
        frames = [frame.convert("RGB") for frame in ImageSequence.Iterator(gif)]
        durations = [frame.info["duration"] for frame in ImageSequence.Iterator(gif)]
    palette = frames[-1].quantize(colors=_COLOUR_COUNT)
    first, *rest = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    first.save(path, save_all=True, append_images=rest, duration=durations, loop=0, optimize=True)


def _segments(line: str) -> list[tuple[str, str, bool]]:
    """(text, colour, bold) runs of one line of ANSI-coloured output."""
    colour, bold, out = _INK, False, []
    for part in re.split(r"(\033\[\d+m)", line):
        code = re.fullmatch(r"\033\[(\d+)m", part)
        if code is None:
            out.append((part, colour, bold))
        elif code[1] == "0":
            colour, bold = _INK, False
        elif code[1] == "1":
            bold = True
        else:
            colour = _ANSI[code[1]]
    return out


def _terminal_gif(path: Path, out: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    fonts = {
        bold: ImageFont.truetype(
            findfont(FontProperties(family="DejaVu Sans Mono", weight=weight)), _FONT_PX
        )
        for bold, weight in ((False, "normal"), (True, "bold"))
    }
    width = max(int(sum(fonts[b].getlength(t) for t, _, b in _segments(x))) for x in lines)
    image = Image.new("RGB", (width + 2 * _PAD_PX, len(lines) * _LINE_PX + 2 * _PAD_PX), _PAPER)
    draw = ImageDraw.Draw(image)
    step_one = next(i for i, line in enumerate(lines) if "STEP 1" in line)
    intro_end = sum(bool(line.strip()) for line in lines[:step_one])
    frames, durations = [image.copy()], [_LINE_MS]
    for row, line in enumerate(lines):
        x = float(_PAD_PX)
        for text, colour, bold in _segments(line):
            draw.text((x, _PAD_PX + row * _LINE_PX), text, fill=colour, font=fonts[bold])
            x += fonts[bold].getlength(text)
        if line.strip():
            frames.append(image.copy())
            durations.append(_LINE_MS)
        else:  # a blank line ends a block: hold it so it can be read
            durations[-1] = _PAUSE_MS
    durations[intro_end] = _INTRO_MS
    durations[-1] = _END_MS
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the GIF; return 0."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("assets"))
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _terminal_gif(args.results / "demo" / "stale_batch.ansi", args.out_dir / "catch_bug.gif")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
