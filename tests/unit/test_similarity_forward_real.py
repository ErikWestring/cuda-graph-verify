"""Forward similarity on the real CPU code: a tolerance band, five agreeing shapes, five faults.

No fake model: the reference is the real TransformerLens oracle (``make_oracle``) and the subject
is the real ``fastmath.forward_last`` on that oracle's own parameters. The failing cases plant one
fault in the subject's input or in torch's softmax during its call, so the logits must leave the
float32-noise band. Oracle (``playbook_test_strategy.md`` Sec 3 step 5): differential (fast
forward vs oracle) and metamorphic (a changed input or op must move the logits).
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import cast
from unittest.mock import patch

import pytest
import torch

from cgeval.core import fastmath
from cgeval.core.oracle_model import make_oracle, oracle_last_logits
from cgeval.core.spec import Depth, ModelSpec

# Limit: a heuristic, checked against the measured configurations, not a proven forward error bound
# for the network. It borrows the form of the inner-product constant gamma_n = n*u / (1 - n*u),
# u = 2**-24 (Higham, Accuracy and Stability of Numerical Algorithms, Sec. 3.1), with
# n = depth*(5*d_model + d_mlp) + d_model the accumulated reduction length of one forward path, and
# scales it by max|logit|. Higham's result covers one inner product relative to its |x|.|y|, not a
# composed network. Measured: legitimate spread 3.6e-7 over 360 configs (limit 1.3e-5 to 9.5e-5, so
# it is loose); the planted faults below (softmax x(1+1e-3), weight +1e-3) exceed it. Weakness:
# faults below the limit (about 1e-5 relative) pass unseen.
#
# Second, tighter level (the reasonable one): the same heuristic with the Higham and Mary (SIAM J.
# Sci. Comput. 2019) form lambda * sqrt(n) * u, lambda = 6. Their 1 - 2n*exp(-lambda**2 / 2) is for
# one inner product, assumes independent mean-zero rounding errors, and 2n*exp(-18) is under 2e-5
# here. No union bound over the output elements is taken, so it is no per-run failure probability.
# All comparisons use rtol=0 (torch.allclose adds rtol=1e-5 by default).
# For shape (1,32,4,64) the levels are 2.8e-6 (probabilistic) and 7.5e-6 (gamma_n), against a
# measured noise of 3.6e-7. A softmax scale of 2e-5 moves the logits by 4.4e-6: caught by the
# probabilistic level only.
_U = 2.0**-24
_LAMBDA = 6.0
_P = 13


def _tokens(shift: int = 0, n: int = 16) -> torch.Tensor:
    return torch.tensor([[(i + shift) % _P, (2 * i + shift) % _P, _P] for i in range(n)])


def _atol(depth: int, d_model: int, d_mlp: int, expected: torch.Tensor) -> float:
    n = depth * (5 * d_model + d_mlp) + d_model
    gamma_n = n * _U / (1.0 - n * _U)
    return gamma_n * float(expected.abs().max())


def _atol_probabilistic(depth: int, d_model: int, d_mlp: int, expected: torch.Tensor) -> float:
    n = depth * (5 * d_model + d_mlp) + d_model
    return _LAMBDA * n**0.5 * _U * float(expected.abs().max())


def _setup(
    depth: int, d_model: int, n_heads: int, d_mlp: int, seed: int
) -> tuple[fastmath.Params, torch.Tensor]:
    spec = ModelSpec(p=_P, d_model=d_model, n_heads=n_heads, d_mlp=d_mlp, depth=Depth(depth))
    model = make_oracle(spec, seed)
    params = {k: v.detach().clone() for k, v in model.named_parameters()}
    return params, oracle_last_logits(model, _tokens()).detach()


@pytest.mark.parametrize(
    ("depth", "d_model", "n_heads", "d_mlp", "seed"),
    [(1, 32, 4, 64, 0), (2, 32, 4, 64, 1), (1, 48, 6, 96, 2), (2, 16, 2, 32, 3), (1, 32, 4, 64, 4)],
)
def test_forward_similarity_the_fast_forward_matches_the_oracle_for_any_shape_and_seed(
    depth: int, d_model: int, n_heads: int, d_mlp: int, seed: int
) -> None:
    params, expected = _setup(depth, d_model, n_heads, d_mlp, seed)
    got = fastmath.forward_last(params, _tokens())
    atol = _atol(depth, d_model, d_mlp, expected)
    assert torch.allclose(got, expected, atol=atol, rtol=0.0), (
        float((got - expected).abs().max()),
        atol,
    )


@contextmanager
def _softmax_scaled() -> Generator[None]:
    real = cast(Callable[..., torch.Tensor], torch.Tensor.softmax)

    def scaled(*args: object, **kwargs: object) -> torch.Tensor:
        return real(*args, **kwargs) * (1.0 + 1e-3)

    with patch.object(torch.Tensor, "softmax", scaled):
        yield


def _nudge(key: str) -> Callable[[fastmath.Params], fastmath.Params]:
    def apply(params: fastmath.Params) -> fastmath.Params:
        return {k: v + 1e-3 if k == key else v for k, v in params.items()}

    return apply


def test_forward_similarity_a_scaled_softmax_leaves_the_noise_band() -> None:
    params, expected = _setup(1, 32, 4, 64, 0)
    with _softmax_scaled():
        got = fastmath.forward_last(params, _tokens())
    assert not torch.allclose(got, expected, atol=_atol(1, 32, 64, expected), rtol=0.0)


@pytest.mark.parametrize("key", ["embed.W_E", "blocks.0.mlp.W_in", "blocks.0.attn.W_Q"])
def test_forward_similarity_one_nudged_weight_leaves_the_noise_band(key: str) -> None:
    params, expected = _setup(1, 32, 4, 64, 0)
    got = fastmath.forward_last(_nudge(key)(params), _tokens())
    assert not torch.allclose(got, expected, atol=_atol(1, 32, 64, expected), rtol=0.0)


def test_forward_similarity_the_parameters_of_another_seed_leave_the_noise_band() -> None:
    _, expected = _setup(1, 32, 4, 64, 0)
    other, _ = _setup(1, 32, 4, 64, 1)
    assert not torch.allclose(
        fastmath.forward_last(other, _tokens()), expected, atol=_atol(1, 32, 64, expected), rtol=0.0
    )


@pytest.mark.parametrize(
    ("depth", "d_model", "n_heads", "d_mlp", "seed"),
    [(1, 32, 4, 64, 0), (2, 32, 4, 64, 1), (1, 48, 6, 96, 2), (2, 16, 2, 32, 3), (1, 32, 4, 64, 4)],
)
def test_forward_similarity_the_fast_forward_stays_inside_the_probabilistic_level(
    depth: int, d_model: int, n_heads: int, d_mlp: int, seed: int
) -> None:
    params, expected = _setup(depth, d_model, n_heads, d_mlp, seed)
    got = fastmath.forward_last(params, _tokens())
    atol = _atol_probabilistic(depth, d_model, d_mlp, expected)
    assert torch.allclose(got, expected, atol=atol, rtol=0.0), (
        float((got - expected).abs().max()),
        atol,
    )


def test_forward_similarity_a_2e_5_softmax_scale_is_caught_by_the_probabilistic_level_only() -> (
    None
):
    params, expected = _setup(1, 32, 4, 64, 0)
    real = cast(Callable[..., torch.Tensor], torch.Tensor.softmax)

    def scaled(*args: object, **kwargs: object) -> torch.Tensor:
        return real(*args, **kwargs) * (1.0 + 2e-5)

    with patch.object(torch.Tensor, "softmax", scaled):
        got = fastmath.forward_last(params, _tokens())
    assert not torch.allclose(
        got, expected, atol=_atol_probabilistic(1, 32, 64, expected), rtol=0.0
    )
    assert torch.allclose(got, expected, atol=_atol(1, 32, 64, expected), rtol=0.0)
