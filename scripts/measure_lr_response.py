"""Memorisation and grokking steps for many seeds at several learning-rate multiples.

Trains the vectorized trainer on the same seeds at each multiple of the Nanda learning rate and
writes every seed's phase steps to a JSON file (rewritten after each multiple). A seed that never
reaches a phase has step -1. The input to "How many seeds" in docs/method/judging_full_runs.md.

Usage: python scripts/measure_lr_response.py --steps 20000 --out results/lr_response/cgvec_p113.json
"""

import argparse
import json
import sys
import time
from dataclasses import replace

from cgeval.app.api import NANDA_SPEC
from cgeval.app.registry import build_backend
from cgeval.core.phase_fsm import Phase
from cgeval.core.ports import BackendName, MemorySink
from cgeval.core.spec import SeedPlan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--steps", type=int, required=True, help="training steps per run")
    _ = parser.add_argument("--every", type=int, default=10, help="metrics interval in steps")
    _ = parser.add_argument("--seeds", type=int, default=50, help="number of seeds from 1000")
    _ = parser.add_argument(
        "--multiples", type=float, nargs="+", default=[1.0, 2.0, 3.0], help="lr multiples"
    )
    _ = parser.add_argument("--out", required=True, help="JSON output path")
    args = parser.parse_args(argv)
    base = replace(NANDA_SPEC, n_steps=int(args.steps), metrics_every_steps=int(args.every))
    seeds = tuple(range(1000, 1000 + int(args.seeds)))
    results: dict[str, dict[str, list[int]]] = {}
    for multiple in [float(m) for m in args.multiples]:
        spec = replace(base, optim=replace(base.optim, lr=base.optim.lr * multiple))
        started = time.monotonic()
        run = build_backend(BackendName.VECTORIZED, spec, SeedPlan().split).train(
            seeds, MemorySink()
        )
        results[str(multiple)] = {p.name: [int(s) for s in run.phases[:, p]] for p in Phase}
        with open(str(args.out), "w", encoding="utf-8") as handle:
            json.dump(
                {"steps": args.steps, "every": args.every, "seeds": seeds, "lr_multiple": results},
                handle,
            )
        for p in (Phase.MEMORIZED, Phase.GROKKING, Phase.GROKKED):
            reached = sorted(s for s in results[str(multiple)][p.name] if s >= 0)
            median = reached[len(reached) // 2] if reached else None
            _ = sys.stdout.write(
                f"lr x{multiple:g} {p.name}: {len(reached)}/{len(seeds)} reached, "
                f"median of reached {median}\n"
            )
        _ = sys.stderr.write(f"lr x{multiple:g} took {time.monotonic() - started:.0f}s\n")
        _ = sys.stderr.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
