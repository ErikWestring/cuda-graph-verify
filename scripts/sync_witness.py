"""Host-sync witness: which source lines make PyTorch synchronise, per GPU lane.

Trains each lane for a short window under ``torch.cuda.set_sync_debug_mode("warn")``. PyTorch warns
at every call that forces a host-device sync; the warning carries the Python file and line. Writes
``results/profile/sync_witness.json`` with the count per ``file:line`` per lane. Run it with
``CUDA_VISIBLE_DEVICES`` set to the 4090.

    uv run python scripts/sync_witness.py
"""

import json
import warnings
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from cgeval.app.api import NANDA_SPEC
from cgeval.app.registry import build_backend
from cgeval.core.ports import BackendName, MemorySink
from cgeval.core.spec import SeedPlan

_LANES = (BackendName.EAGER_GPU, BackendName.CUDAGRAPH, BackendName.VECTORIZED)
_STEPS = 50
_SEEDS = (1000, 1001)
_OUT = Path("results/profile/sync_witness.json")
_SYNC_WARNING = "called a synchronizing CUDA operation"


def _count_syncs(lane: BackendName) -> dict[str, int]:
    spec = replace(NANDA_SPEC, n_steps=_STEPS, metrics_every_steps=_STEPS, flush_every_steps=_STEPS)
    backend = build_backend(lane, spec, SeedPlan().split)
    _ = backend.train(_SEEDS, MemorySink())  # warm-up and capture outside the window
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _ = backend.train(_SEEDS, MemorySink())
    finally:
        torch.cuda.set_sync_debug_mode("default")
    hits = Counter(
        f"{Path(w.filename).name}:{w.lineno}" for w in caught if _SYNC_WARNING in str(w.message)
    )
    return dict(hits.most_common())


def main() -> None:
    result = {
        "window": f"{len(_SEEDS)} seeds x {_STEPS} steps after one warm-up run",
        "syncs_by_line": {lane.value: _count_syncs(lane) for lane in _LANES},
    }
    _OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
