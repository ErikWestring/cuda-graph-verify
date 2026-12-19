"""Measure the max ULP error of exp, log, softmax and log_softmax against fp64 (ADR-0002 c_f).

Run: CUDA_VISIBLE_DEVICES=0 uv run python utils/measure_exp_log_ulp.py   (4090 only)
"""

from collections.abc import Callable

import torch

from cgeval.core.numerics.ulp import ulp_distance

_N_POINTS = 4_000_000
_SEED = 0
_Op = Callable[[torch.Tensor], torch.Tensor]


def _max_ulp(op: _Op, arg: torch.Tensor, device: str) -> int:
    got = op(arg.to(device)).cpu().numpy()
    ref = op(arg.double()).float().numpy()
    return int(ulp_distance(got, ref).max())


def _measure(device: str) -> dict[str, int]:
    gen = torch.Generator().manual_seed(_SEED)
    exp_in = (-30 * torch.rand(_N_POINTS, generator=gen, dtype=torch.float64)).float()
    log_in = (1 + 511 * torch.rand(_N_POINTS, generator=gen, dtype=torch.float64)).float()
    scores = torch.randn(1024, 512, generator=gen, dtype=torch.float64).float()
    return {
        "exp": _max_ulp(torch.exp, exp_in, device),
        "log": _max_ulp(torch.log, log_in, device),
        "softmax": _max_ulp(lambda t: torch.softmax(t, -1), scores, device),
        "log_softmax": _max_ulp(lambda t: torch.log_softmax(t, -1), scores, device),
    }


def main() -> None:
    print("cpu", _measure("cpu"))
    print(torch.cuda.get_device_name(0), _measure("cuda:0"))


if __name__ == "__main__":
    main()
