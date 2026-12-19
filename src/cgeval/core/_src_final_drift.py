"""Verbatim excerpt of the reference trainer's ``src/grokking/validation/final_drift.py``.

The source's final-scalar drift verdict and replay grade, paired by seed. Never edit below the
first marker; ``tests/contract/test_source_excerpts.py`` pins the code lines.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

from cgeval.core._src_matrices import MATRIX_NAMES


# >>> source src/grokking/validation/final_drift.py:21-131 @1db9f078
DriftRow = dict[str, float | str]

FINAL_METRICS = ("train_loss", "test_loss", "test_acc", "weight_norm")
# Relative |mean diff| below this is numerical noise, not drift (cg runs are deterministic, so an
# untouched cell is bit-identical and never reaches the floor).
_DRIFT_FLOOR_REL = 1e-3
_MIN_NONZERO = 8
# Replay fails when stored vs rerun grok rates differ at this Fisher exact level.
_GROK_RATE_ALPHA = 0.05


def final_metrics(run_dir: Path, seed: int) -> dict[str, float]:
    """FINAL_METRICS from the last metric row of run_dir/seed_<seed>/metrics/scalars.jsonl."""
    path = run_dir / f"seed_{seed}" / "metrics" / "scalars.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if "_config" not in r and r.get("test_acc") is not None]
    if not rows:
        raise ValueError(f"{path}: no metric rows")
    last = rows[-1]
    # The 9 matrices only: adj runs also log norm_W_fourier/_complement, NaN with subspace WD off.
    missing = [m for m in MATRIX_NAMES if f"norm_{m}" not in last]
    if missing:
        raise ValueError(f"{path}: last row lacks norm_* for {missing}")
    norms = [float(last[f"norm_{m}"]) for m in MATRIX_NAMES]
    metrics = {k: float(last[k]) for k in FINAL_METRICS if k != "weight_norm"}
    metrics["weight_norm"] = math.sqrt(sum(v * v for v in norms))
    bad = [k for k, v in metrics.items() if not math.isfinite(v)]
    if bad:
        raise ValueError(f"{path}: non-finite final {bad}")
    return metrics


def drift_verdict(diffs: list[float], base_mean: float) -> str:
    """IDENTICAL | NO_DRIFT | DRIFT_UP | DRIFT_DOWN for paired diffs (candidate − base)."""
    nonzero = [d for d in diffs if d != 0.0]
    if not nonzero:
        return "IDENTICAL"
    mean = sum(diffs) / len(diffs)
    same_sign = all(d > 0 for d in nonzero) or all(d < 0 for d in nonzero)
    big = abs(mean) > _DRIFT_FLOOR_REL * max(abs(base_mean), 1e-12)
    if same_sign and big and len(nonzero) >= _MIN_NONZERO:
        return "DRIFT_UP" if mean > 0 else "DRIFT_DOWN"
    return "NO_DRIFT"


def paired_drift(pairs: list[tuple[dict[str, float], dict[str, float]]]) -> dict[str, DriftRow]:
    """metric -> {verdict, base_mean, mean_diff} over per-seed (base, candidate) final metrics."""
    if not pairs:
        raise ValueError("paired_drift: no seed pairs")
    out: dict[str, DriftRow] = {}
    for m in FINAL_METRICS:
        diffs = [c[m] - b[m] for b, c in pairs]
        base_mean = sum(b[m] for b, _ in pairs) / len(pairs)
        out[m] = {
            "verdict": drift_verdict(diffs, base_mean),
            "base_mean": base_mean,
            "mean_diff": sum(diffs) / len(diffs),
        }
    return out


@dataclass(frozen=True)
class ReplayGrade:
    seeds: tuple[int, ...]
    fsm_changed: tuple[int, ...]  # seeds whose GROKKED verdict differs (informational only)
    stored_grokked: int
    rerun_grokked: int
    grok_rate_p: float  # two-sided Fisher exact p, stored vs rerun GROKKED counts
    metrics: dict[str, DriftRow]

    @property
    def is_changed(self) -> bool:
        # Single seeds may flip verdict; only the overall grok rate must stay consistent.
        rate_changed = self.grok_rate_p < _GROK_RATE_ALPHA
        return rate_changed or any(str(r["verdict"]).startswith("DRIFT") for r in self.metrics.values())


def _grokked(run_dir: Path, seed: int) -> bool:
    """FSM verdict: seed_result.json grok_step is the FSM's GROKKED transition step, or null."""
    path = run_dir / f"seed_{seed}" / "seed_result.json"
    rec = json.loads(path.read_text())
    if rec.get("status") != "success":
        raise ValueError(f"{path}: status {rec.get('status')!r}")
    return rec.get("grok_step") is not None


def grade_replay(stored: Path, rerun: Path) -> ReplayGrade:
    """Grade a rerun against a stored known-good run, same seeds.

    Both dirs hold seed_<N>/ (seed_result.json + metrics/scalars.jsonl), e.g. an experiment's runs/.
    The rerun's seeds decide the pairing; each must exist in the stored run.
    """
    seeds = tuple(sorted(int(p.parent.name.removeprefix("seed_")) for p in rerun.glob("seed_*/seed_result.json")))
    if not seeds:
        raise FileNotFoundError(f"{rerun}: no seed_*/seed_result.json")
    # An interrupted rerun pairs only its finished seeds; under _MIN_NONZERO pairs no drift can be
    # flagged, so a 1-seed grade passed a +6 weight_norm single-seed diff as NO_DRIFT.
    unfinished = sorted(d.name for d in rerun.glob("seed_*") if not (d / "seed_result.json").exists())
    if unfinished:
        raise FileNotFoundError(f"{rerun}: unfinished seed dirs {unfinished} (no seed_result.json)")
    missing = [s for s in seeds if not (stored / f"seed_{s}" / "seed_result.json").exists()]
    if missing:
        raise FileNotFoundError(f"{stored}: stored run lacks seeds {missing}")
    base = [_grokked(stored, s) for s in seeds]
    cand = [_grokked(rerun, s) for s in seeds]
    fsm_changed = tuple(s for s, b, c in zip(seeds, base, cand, strict=True) if b != c)
    n, n_base, n_cand = len(seeds), sum(base), sum(cand)
    table = np.array([[n_base, n - n_base], [n_cand, n - n_cand]])
    p = float(fisher_exact(table, alternative="two-sided").pvalue)
    pairs = [(final_metrics(stored, s), final_metrics(rerun, s)) for s in seeds]
    return ReplayGrade(seeds, fsm_changed, n_base, n_cand, p, paired_drift(pairs))
# <<< source
