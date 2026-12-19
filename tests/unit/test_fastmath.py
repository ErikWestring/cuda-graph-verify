from dataclasses import replace

import pytest
import torch
from transformer_lens import HookedTransformer

from cgeval.app.api import NANDA_SPEC
from cgeval.core import fastmath
from cgeval.core.errors import SpecError
from cgeval.core.oracle_model import make_oracle, make_oracle_optimizer, oracle_last_logits
from cgeval.core.spec import Depth, ModelSpec, OptimSpec
from cgeval.core.torch_calls import backward, optimizer_step

_OPTIM = OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0)
_P = NANDA_SPEC.model.p
_TOKENS = torch.tensor([[i % _P, (2 * i) % _P, _P] for i in range(16)])
_LABELS = torch.tensor([(i % _P + (2 * i) % _P) % _P for i in range(16)])
_DEPTHS = [1, 2]


def _spec(n_layers: int) -> ModelSpec:
    return replace(NANDA_SPEC.model, depth=Depth(n_layers))


def _params(model: HookedTransformer) -> fastmath.Params:
    return {k: p.detach().clone() for k, p in model.named_parameters()}


def _oracle_loss(model: HookedTransformer) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(oracle_last_logits(model, _TOKENS), _LABELS)


@pytest.mark.parametrize("n_layers", _DEPTHS)
def test_forward_matches_the_oracle_to_float32_noise(n_layers: int) -> None:
    model = make_oracle(_spec(n_layers), 0)
    expected = oracle_last_logits(model, _TOKENS).detach()
    assert fastmath.n_layers_of(_params(model)) == n_layers
    got = fastmath.forward_last(_params(model), _TOKENS)
    assert torch.allclose(got, expected, atol=1e-5, rtol=0.0)


@pytest.mark.parametrize("n_layers", _DEPTHS)
def test_grad_matches_autograd_on_the_oracle(n_layers: int) -> None:
    model = make_oracle(_spec(n_layers), 0)
    backward(_oracle_loss(model))
    stacked = {k: p.detach()[None].clone() for k, p in model.named_parameters()}
    result = fastmath.batched_grad(stacked, _TOKENS, _LABELS)
    # rtol=0 (torch's default adds a hidden 1e-5 relative term). Measured on depth 1 and 2: loss
    # error <= 2.4e-7, gradient error <= 3.2e-8 (max |grad| 0.06-0.09); atol 1e-6 sits above both.
    # In the margin's relative unit (max abs error over the max |reference| of the same quantity,
    # 8 seeds, depth 1 and 2): loss <= 1.8e-7 (1.5 float32 eps), grad <= 4.5e-7 (3.8 eps), last-
    # position logits <= 5.1e-7 (4.3 eps); eps = 1.19e-7.
    assert torch.allclose(result.loss[0], _oracle_loss(model).detach(), atol=1e-6, rtol=0.0)
    for name, p in model.named_parameters():
        assert p.grad is not None
        assert torch.allclose(result.grads[name][0], p.grad, atol=1e-6, rtol=0.0), name


def test_adamw_steps_match_torch_adamw() -> None:
    model = make_oracle(_spec(1), 0)
    adamw = fastmath.VecAdamW.create({k: p[None] for k, p in _params(model).items()}, _OPTIM)
    opt = make_oracle_optimizer(model, _OPTIM)
    for _ in range(3):
        opt.zero_grad()
        backward(_oracle_loss(model))
        grads = {k: p.grad[None].clone() for k, p in model.named_parameters() if p.grad is not None}
        optimizer_step(opt)
        adamw.step(grads)
    assert float(adamw.step_t) == 3.0
    for name, p in model.named_parameters():
        assert torch.allclose(adamw.params[name][0], p.detach(), rtol=1e-5, atol=1e-7), name


def test_seeds_are_independent_under_vmap() -> None:
    pa, pb = _params(make_oracle(_spec(1), 0)), _params(make_oracle(_spec(1), 1))
    both = {k: torch.stack([pa[k], pb[k]]) for k in pa}
    batched = fastmath.batched_grad(both, _TOKENS, _LABELS).grads
    solo = fastmath.batched_grad({k: v[1:] for k, v in both.items()}, _TOKENS, _LABELS).grads
    assert all(torch.equal(batched[k][1], solo[k][0]) for k in batched)


def test_eval_matches_the_grad_aux() -> None:
    stacked = {k: p[None] for k, p in _params(make_oracle(_spec(1), 0)).items()}
    loss, acc = fastmath.batched_eval(stacked, _TOKENS, _LABELS)
    result = fastmath.batched_grad(stacked, _TOKENS, _LABELS)
    assert torch.equal(loss, result.loss)
    assert torch.equal(acc, result.acc)


def test_params_without_a_block_are_rejected() -> None:
    with pytest.raises(SpecError, match=r"blocks\.0\.attn\.W_Q"):
        fastmath.n_layers_of({"embed.W_E": torch.zeros(2, 2)})
