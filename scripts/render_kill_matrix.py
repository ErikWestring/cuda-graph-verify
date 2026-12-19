"""Render results/kill_matrix.json as a one-row strip: assets/kill_matrix.svg.

Run: ``uv run python scripts/render_kill_matrix.py`` (matplotlib is in the dev group).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

_ROOT = Path(__file__).resolve().parent.parent
_COLOURS = {"killed": "#2e9e5b", "not_run": "#a8a8a8", "survived": "#d64545"}


def render(matrix_path: Path, out_path: Path) -> None:
    rows = json.loads(matrix_path.read_text())["rows"]
    unknown = {r["status"] for r in rows} - set(_COLOURS)
    if unknown:
        raise ValueError(f"unknown status in {matrix_path}: {sorted(unknown)}")
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for i, row in enumerate(rows):
        ax.add_patch(plt.Rectangle((i, 0), 0.92, 1, color=_COLOURS[row["status"]]))
        ax.text(i + 0.46, -0.06, row["bug"], rotation=60, ha="right", va="top", fontsize=7)
        stage = row["expected_first_red"].split("_")[0]
        ax.text(i + 0.46, 0.5, stage, ha="center", va="center", fontsize=7, color="white")
    ax.set_xlim(0, len(rows))
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.legend(
        handles=[Patch(color=c, label=s) for s, c in _COLOURS.items()],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.2),
        ncol=3,
        frameon=False,
    )
    fig.savefig(out_path, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    render(_ROOT / "results" / "kill_matrix.json", _ROOT / "assets" / "kill_matrix.svg")
