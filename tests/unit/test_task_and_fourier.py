import math

import pytest
import torch

from cgeval.core import task as task_module
from cgeval.core.errors import DataContractError, SpecError
from cgeval.core.fourier import (
    TOP_K,
    fourier_concentration,
    key_frequencies,
    neuron_key_frequencies,
)
from cgeval.core.spec import Depth
from cgeval.core.task import (
    DEFAULT_MOD_ADD_P,
    FOURIER_PRESET_P,
    TaskName,
    TaskSpec,
    make_split,
)

_KEYS = (3, 17, 29, 41, 53)


def _embedding(p: int, keys: tuple[int, ...], noise: float, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    n = torch.arange(p, dtype=torch.float32)
    directions = torch.randn(len(keys), 8, generator=gen)
    rows = sum(
        torch.cos(2 * math.pi * k * n / p)[:, None] * directions[i] for i, k in enumerate(keys)
    )
    assert isinstance(rows, torch.Tensor)
    rows = rows + noise * torch.randn(p, 8, generator=gen)
    return torch.cat([rows, torch.zeros(1, 8)])  # the '=' token row


def test_the_preset_has_p_113_and_a_fourier_readout() -> None:
    task = TaskSpec(TaskName.MOD_ADD_113, FOURIER_PRESET_P)
    assert task.has_fourier_readout


def test_the_preset_refuses_another_modulus() -> None:
    with pytest.raises(SpecError):
        TaskSpec(TaskName.MOD_ADD_113, 97)


@pytest.mark.parametrize("p", [1, 0, 100, 91])
def test_a_non_prime_modulus_is_refused(p: int) -> None:
    with pytest.raises(SpecError):
        TaskSpec(TaskName.MOD_ADD, p)


def test_plain_mod_add_has_no_fourier_readout() -> None:
    assert not TaskSpec(TaskName.MOD_ADD, DEFAULT_MOD_ADD_P).has_fourier_readout


def test_a_third_depth_is_unrepresentable() -> None:
    assert [d.value for d in Depth] == [1, 2]
    with pytest.raises(ValueError, match="3"):
        Depth(3)


def test_a_pure_key_frequency_embedding_concentrates_fully() -> None:
    w_e = _embedding(FOURIER_PRESET_P, _KEYS, noise=0.0)
    assert fourier_concentration(w_e, FOURIER_PRESET_P) == pytest.approx(1.0, abs=1e-4)
    assert key_frequencies(w_e, FOURIER_PRESET_P) == frozenset(_KEYS)


def test_a_noise_embedding_sits_near_the_uniform_share() -> None:
    gen = torch.Generator().manual_seed(1)
    w_e = torch.randn(FOURIER_PRESET_P + 1, 64, generator=gen)
    share = fourier_concentration(w_e, FOURIER_PRESET_P)
    assert share < 3 * TOP_K / (FOURIER_PRESET_P // 2)
    assert len(key_frequencies(w_e, FOURIER_PRESET_P)) == TOP_K


def test_the_readout_ignores_the_equals_token_row() -> None:
    w_e = _embedding(FOURIER_PRESET_P, _KEYS, noise=0.05)
    changed = w_e.clone()
    changed[-1] = 100.0
    assert fourier_concentration(changed, FOURIER_PRESET_P) == fourier_concentration(
        w_e, FOURIER_PRESET_P
    )


def test_a_too_small_embedding_is_refused() -> None:
    with pytest.raises(SpecError):
        fourier_concentration(torch.zeros(5, 4), FOURIER_PRESET_P)


def test_neurons_tuned_to_one_frequency_give_that_key_frequency() -> None:
    p, d_mlp = FOURIER_PRESET_P, 6
    n = torch.arange(p + 1, dtype=torch.float32)
    w_e = torch.cos(2 * math.pi * 7 * n / p)[:, None].repeat(1, 4)
    w_in = torch.ones(4, d_mlp)
    assert neuron_key_frequencies(w_in, w_e, p) == frozenset({7})


def test_a_source_that_returns_the_wrong_dataset_type_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _wrong(view: object) -> tuple[object, object]:
        del view
        return object(), object()

    monkeypatch.setattr(task_module, "make_dataset", _wrong)
    with pytest.raises(DataContractError, match="modular-arithmetic"):
        _ = make_split(13, 0.5, 0)


def test_a_flat_spectrum_gives_no_key_frequency() -> None:
    gen = torch.Generator().manual_seed(2)
    w_e = torch.randn(FOURIER_PRESET_P + 1, 4, generator=gen)
    w_in = torch.randn(4, 64, generator=gen)
    assert neuron_key_frequencies(w_in, w_e, FOURIER_PRESET_P) == frozenset()
