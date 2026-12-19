"""Drift and spread of one matmul's rounding error: a fixed weight matrix, many random inputs.

Every trial is one random input row times the same W. The error is out - exact, with exact
computed in FP64 from the same FP32 values. Printed per precision:

- std and mean of the signed error, over all trials and outputs;
- growth: |sum of e over trials| / sqrt(sum of e^2), median and max over outputs. About 1 for
  errors that cancel, sqrt(trials) for an error that pushes the same way every time;
- shrink: the same ratio for e * sign(exact), which catches a pull toward or away from zero.

Usage (4090 only): uv run python utils/measure_tf32_op_drift.py [--batches 100]
"""

import argparse
import sys
from collections.abc import Callable, Sequence

import torch

_D_MODEL = 128
_BATCH = 3830
_OUTPUTS: dict[str, int] = {"mlp_in_128x512": 512, "unembed_128x114": 114}
_INPUTS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "normal": lambda x: x,
    "relu": torch.relu,
}
_PRECISIONS: dict[str, str] = {"fp32": "highest", "tf32": "high"}


def _growth(total: torch.Tensor, square: torch.Tensor) -> str:
    ratio = total.abs() / square.sqrt()
    return f"{float(ratio.median()):.2f}/{float(ratio.max()):.2f}"


def _measure(precision: str, outputs: int, shape_input: str, batches: int) -> str:
    """One line of statistics for one precision, matrix size and input distribution."""
    torch.set_float32_matmul_precision(_PRECISIONS[precision])
    gen = torch.Generator(device="cuda").manual_seed(0)
    weight = torch.randn(_D_MODEL, outputs, device="cuda", generator=gen) / _D_MODEL**0.5
    total = torch.zeros(outputs, device="cuda", dtype=torch.float64)
    square, signed = total.clone(), total.clone()
    for _ in range(batches):
        raw = torch.randn(_BATCH, _D_MODEL, device="cuda", generator=gen)
        x = _INPUTS[shape_input](raw)
        out = x @ weight
        exact = x.double() @ weight.double()
        error = out.double() - exact
        total += error.sum(0)
        square += error.square().sum(0)
        signed += (error * exact.sign()).sum(0)
    count = batches * _BATCH * outputs
    std = (float(square.sum()) / count - (float(total.sum()) / count) ** 2) ** 0.5
    return (
        f"std={std:.3e} mean={float(total.sum()) / count:+.3e} "
        f"growth_med/max={_growth(total, square)} shrink_med/max={_growth(signed, square)}"
    )


def _long_dot(precision: str, length: int) -> str:
    """Dot products of ``length`` terms: 64 x 64 outputs, error relative to sum |x||w|."""
    torch.set_float32_matmul_precision(_PRECISIONS[precision])
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(64, length, device="cuda", generator=gen).abs()
    w = torch.randn(length, 64, device="cuda", generator=gen).abs()
    exact = x.double() @ w.double()  # all-positive terms, so a one-sided error cannot cancel
    error = ((x @ w).double() - exact) / exact
    return f"rel_mean={float(error.mean()):+.3e} rel_std={float(error.std()):.3e}"


def _chain(precision: str, lengths: Sequence[int]) -> list[str]:
    """One batch of vectors multiplied through the same rotation again and again, against FP64."""
    torch.set_float32_matmul_precision(_PRECISIONS[precision])
    gen = torch.Generator(device="cuda").manual_seed(0)
    random = torch.randn(_D_MODEL, _D_MODEL, device="cuda", generator=gen, dtype=torch.float64)
    rotation = torch.matrix_exp(random - random.T).float()  # orthogonal: exp of a skew matrix
    fast = torch.randn(_BATCH, _D_MODEL, device="cuda", generator=gen)
    exact = fast.double()
    lines: list[str] = []
    for step in range(1, max(lengths) + 1):
        fast, exact = fast @ rotation, exact @ rotation.double()
        if step in lengths:
            exact_length = float(exact.square().sum()) ** 0.5
            rel = float((fast.double() - exact).square().sum()) ** 0.5 / exact_length
            grow = float(fast.double().square().sum()) ** 0.5 / exact_length - 1.0
            lines.append(f"steps={step:6d} rel_error={rel:.3e} length_drift={grow:+.3e}")
    return lines


def _long_runs() -> None:
    for length in (128, 4096, 65536, 1_048_576):
        for precision in _PRECISIONS:
            print(f"dot n={length:8d} {precision} {_long_dot(precision, length)}", flush=True)
    for precision in _PRECISIONS:
        for line in _chain(precision, (1, 10, 100, 1000, 10_000)):
            print(f"chain {precision} {line}", flush=True)


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=100)
    batches = parser.parse_args(argv).batches
    if batches < 1:
        parser.error("--batches must be at least 1")
    trials = batches * _BATCH
    print(f"trials={trials} growth 1 = cancels, {trials**0.5:.0f} = same way every time")
    for name, outputs in _OUTPUTS.items():
        for shape_input in _INPUTS:
            for precision in _PRECISIONS:
                line = _measure(precision, outputs, shape_input, batches)
                print(f"{name} {shape_input:6} {precision} {line}", flush=True)
    _long_runs()
    print("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
