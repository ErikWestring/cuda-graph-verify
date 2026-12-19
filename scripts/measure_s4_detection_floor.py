"""Find the smallest planted error that the S4 one-step check catches.

The lane under test is the eager CPU trainer with one thing off by a relative size delta: an AdamW
setting, (``one_weight``) the largest element of the first weight tensor before the step, or
(``softmax``) the first layer's attention pattern scaled by 1 + delta inside the step. The
reference and the fp64 stepper keep the truth. delta = 0 gives the noise floor. S4 fails when its
worst error/bound exceeds 1, so the detection floor is the smallest delta that fails. For the betas,
delta scales 1 - beta, which keeps the value inside [0, 1).

Usage: python scripts/measure_s4_detection_floor.py [--steps 100] [--seeds 1]
"""

import argparse
import sys
from dataclasses import replace

from cgeval.app.api import NANDA_SPEC
from cgeval.app.s4_probe import ONE_WEIGHT, SOFTMAX, worst_ratio
from cgeval.core.spec import SeedPlan

__all__ = ["main"]

_SETTINGS = ("lr", "weight_decay", "eps", "beta1", "beta2", ONE_WEIGHT, SOFTMAX)
_DELTAS = (0.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--steps", type=int, default=100, help="last S4 check step to reach")
    _ = parser.add_argument("--seeds", type=int, default=1, help="number of probe seeds")
    _ = parser.add_argument(
        "--deltas", type=float, nargs="+", default=list(_DELTAS), help="relative error sizes"
    )
    _ = parser.add_argument("--settings", nargs="+", default=list(_SETTINGS), help="what is off")
    args = parser.parse_args(argv)
    spec = replace(NANDA_SPEC, n_steps=int(args.steps))
    seeds = SeedPlan(probe=range(100, 100 + int(args.seeds)))
    _ = sys.stdout.write(f"{'setting':<14}{'delta':>8}{'err/bound':>12}  S4\n")
    for setting in [str(s) for s in args.settings]:
        for delta in [float(d) for d in args.deltas]:
            ratio = worst_ratio(spec, setting, delta, seeds)
            verdict = "FAIL" if ratio > 1 else "pass"
            _ = sys.stdout.write(f"{setting:<14}{delta:>8.0e}{ratio:>12.3g}  {verdict}\n")
            _ = sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
