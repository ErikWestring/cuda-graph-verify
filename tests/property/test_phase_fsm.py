import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from cgeval.core.phase_fsm import PHASE_NAMES, BatchedFSM, GraphPhaseFSM, Phase, Transitions

_FAST = Transitions(memorized_sustain_steps=0, grokked_sustain_steps=0)
_acc = st.floats(0.0, 1.0)
_steps = st.lists(st.tuples(_acc, _acc, st.floats(0.0, 5.0)), min_size=1, max_size=30)


def _scalars(*values: float) -> tuple[torch.Tensor, ...]:
    return tuple(torch.tensor(v, dtype=torch.float32) for v in values)


def _step(fsm: GraphPhaseFSM, train_acc: float, test_acc: float, loss: float = 0.0) -> int:
    fsm.tick()
    fsm.update(*_scalars(train_acc, test_acc, loss))
    return int(fsm.phase_code)


def test_phase_enum_matches_the_source_names() -> None:
    assert tuple(Phase.__members__) == PHASE_NAMES
    assert [p.value for p in Phase] == list(range(len(PHASE_NAMES)))


def test_a_run_walks_the_phases_in_order() -> None:
    fsm = GraphPhaseFSM(_FAST, "cpu")
    accs = [(0.1, 0.0), (1.0, 0.0), (1.0, 0.0), (1.0, 0.6), (1.0, 1.0)]
    seen = [_step(fsm, a, b) for a, b in accs]
    assert seen == [Phase.INIT, Phase.MEMORIZING, Phase.MEMORIZED, Phase.GROKKING, Phase.GROKKED]


def test_test_accuracy_alone_cannot_skip_memorization() -> None:
    fsm = GraphPhaseFSM(_FAST, "cpu")
    assert [_step(fsm, 0.1, 1.0) for _ in range(5)] == [Phase.INIT] * 5


def test_memorized_waits_for_the_sustain_window() -> None:
    fsm = GraphPhaseFSM(Transitions(memorized_sustain_steps=3), "cpu")
    # MEMORIZING latches at step 1; the hold starts at step 2 and fires 3 steps later.
    assert [_step(fsm, 1.0, 0.0) for _ in range(6)] == [1, 1, 1, 1, 2, 2]


def test_wd_boost_holds_from_memorized_until_grokked() -> None:
    fsm = GraphPhaseFSM(_FAST, "cpu", wd_boost=3.0)
    mults: list[float] = []
    for a, b in [(1.0, 0.0), (1.0, 0.0), (1.0, 0.6), (1.0, 1.0)]:
        _ = _step(fsm, a, b)
        mults.append(float(fsm.wd_mult))
    assert mults == [1.0, 3.0, 3.0, 1.0]


def test_grad_cos_gate_is_refused() -> None:
    with pytest.raises(ValueError, match="memorized_grad_cos_sustain"):
        _ = GraphPhaseFSM(Transitions(memorized_grad_cos_sustain=1), "cpu")


@given(_steps)
def test_phase_never_decreases(steps: list[tuple[float, float, float]]) -> None:
    fsm = GraphPhaseFSM(_FAST, "cpu")
    phase = 0
    for a, b, loss in steps:
        nxt = _step(fsm, a, b, loss)
        assert nxt >= phase
        phase = nxt


@given(st.lists(_steps, min_size=2, max_size=4), st.floats(1.0, 4.0))
def test_batched_equals_one_graph_fsm_per_seed(
    runs: list[list[tuple[float, float, float]]], wd_boost: float
) -> None:
    n_steps = min(len(r) for r in runs)
    batched = BatchedFSM(_FAST, n_seeds=len(runs), device="cpu", wd_boost=wd_boost, extra_steps=2)
    singles = [GraphPhaseFSM(_FAST, "cpu", wd_boost=wd_boost, extra_steps=2) for _ in runs]
    for t in range(n_steps):
        columns = [torch.tensor([r[t][i] for r in runs], dtype=torch.float32) for i in range(3)]
        batched.tick()
        batched.update(*columns)
        for fsm, run in zip(singles, runs, strict=True):
            fsm.tick()
            fsm.update(*_scalars(*run[t]))
        assert torch.equal(batched.phase_code, torch.stack([f.phase_code for f in singles]))
        assert torch.equal(batched.wd_mult, torch.stack([f.wd_mult for f in singles]))
