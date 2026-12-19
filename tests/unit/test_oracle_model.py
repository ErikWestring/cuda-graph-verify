import pytest
import torch

from cgeval.app.api import NANDA_SPEC
from cgeval.core.errors import ModelContractError
from cgeval.core.oracle_model import make_oracle, make_oracle_optimizer, oracle_last_logits
from cgeval.core.spec import ModelSpec, OptimSpec
from cgeval.core.torch_calls import backward, optimizer_step

_SPEC = NANDA_SPEC.model
_OPTIM = OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0)


def _tokens(n: int = 5) -> torch.Tensor:
    return torch.tensor([[i % 113, (2 * i) % 113, 113] for i in range(n)])


def test_logits_have_one_row_per_example_and_p_columns() -> None:
    assert oracle_last_logits(make_oracle(_SPEC, 0), _tokens()).shape == (5, 113)


def test_equal_seeds_give_equal_models_and_different_seeds_do_not() -> None:
    a, b, c = (oracle_last_logits(make_oracle(_SPEC, s), _tokens()) for s in (0, 0, 1))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_model_is_float32_without_normalisation() -> None:
    names = [name for name, _ in make_oracle(_SPEC, 0).named_parameters()]
    assert not [n for n in names if "ln" in n]
    assert {p.dtype for p in make_oracle(_SPEC, 0).parameters()} == {torch.float32}


def test_attention_is_causal() -> None:
    model = make_oracle(_SPEC, 0)
    changed = _tokens().clone()
    changed[:, 2] = (changed[:, 2] + 1) % 113
    full: torch.Tensor = model(_tokens())
    full_changed: torch.Tensor = model(changed)
    assert torch.equal(full[:, :2], full_changed[:, :2])


def test_nanda_sized_model_has_about_228k_parameters() -> None:
    big = make_oracle(ModelSpec(p=113, d_model=128, n_heads=4, d_mlp=512), 0)
    assert abs(sum(p.numel() for p in big.parameters()) - 228_000) < 2000


def test_a_model_under_the_parameter_floor_is_rejected() -> None:
    with pytest.raises(ModelContractError, match="parameter count"):
        make_oracle(ModelSpec(p=2, d_model=2, n_heads=1, d_mlp=2), 0)


def test_one_adamw_step_lowers_the_loss() -> None:
    model = make_oracle(_SPEC, 0)
    opt = make_oracle_optimizer(model, _OPTIM)
    labels = torch.tensor([(i % 113 + (2 * i) % 113) % 113 for i in range(5)])
    before = torch.nn.functional.cross_entropy(oracle_last_logits(model, _tokens()), labels)
    backward(before)
    optimizer_step(opt)
    after = torch.nn.functional.cross_entropy(oracle_last_logits(model, _tokens()), labels)
    assert after < before
