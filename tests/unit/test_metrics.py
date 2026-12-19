import torch
from torch.testing import assert_close

from cgeval.app.api import NANDA_SPEC
from cgeval.core import fastmath
from cgeval.core.metrics import FIELD_NAMES, MetricName, record_metrics
from cgeval.core.oracle_model import make_oracle
from cgeval.core.spec import OptimSpec

_SPEC = NANDA_SPEC.model
_SEEDS = (0, 1)
# float32 recording vs a float64 recomputation differs by at most one float32 ulp, 2**-23 relative
# (measured 7.3e-8 and 7.9e-8, under half an ulp); every other column here matches bit for bit.
_FP32_ULP = 2.0**-23
_OPTIM = OptimSpec(lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=1.0)


def _norm(t: torch.Tensor) -> torch.Tensor:
    return (t * t).sum().sqrt()


def _stacked() -> fastmath.Params:
    per_seed = [dict(make_oracle(_SPEC, s).named_parameters()) for s in _SEEDS]
    return {k: torch.stack([p[k].detach() for p in per_seed]) for k in per_seed[0]}


def _recorded() -> tuple[fastmath.VecAdamW, fastmath.Params]:
    tokens = torch.tensor([[i % 13, (3 * i) % 13, 13] for i in range(20)])
    labels = (tokens[:, 0] + tokens[:, 1]) % 13
    state = fastmath.VecAdamW.create(_stacked(), _OPTIM)
    grads = fastmath.batched_grad(state.params, tokens, labels).grads
    state.step(grads)
    record_metrics(state, grads)
    return state, grads


def _entropy(tensors: list[torch.Tensor]) -> torch.Tensor:
    w = torch.cat([t.reshape(-1).abs() for t in tensors]).double()
    p = w[w > 0] / w.sum()
    return -(p * p.log()).sum()


def test_metric_names_are_the_source_field_order() -> None:
    assert [m.name.lower() for m in MetricName] == [n.lower() for n in FIELD_NAMES]
    assert [m.value for m in MetricName] == list(range(len(FIELD_NAMES)))


def test_weight_columns_match_a_direct_per_seed_computation() -> None:
    state, _ = _recorded()
    row = state.static_row
    for s in range(len(_SEEDS)):
        params = [p[s] for p in state.params.values()]
        assert_close(
            row[s, MetricName.NORM_W_IN],
            _norm(state.params["blocks.0.mlp.W_in"][s]),
            rtol=1e-5,  # measured 7.4e-7 at p=113 (fp32 norm vs recompute)
            atol=0.0,
        )
        total = torch.stack([(p * p).sum() for p in params]).sum().sqrt()
        assert_close(row[s, MetricName.TOTAL_PARAM_NORM], total, rtol=1e-5, atol=0.0)
        # float32 recording vs float64 recomputation, absolute limit only (rtol=0): measured max
        # error 5.1e-7 over both entropies and all seeds; atol 1e-5 is about 20x above it.
        got = row[s, MetricName.WEIGHT_ENTROPY].double()
        assert_close(got, _entropy(params), rtol=0.0, atol=1e-5)
        w_u = [state.params["unembed.W_U"][s]]
        assert_close(row[s, MetricName.ENTROPY_W_U].double(), _entropy(w_u), rtol=0.0, atol=1e-5)


def test_grad_columns_match_a_direct_per_seed_computation() -> None:
    state, grads = _recorded()
    row = state.static_row
    for s in range(len(_SEEDS)):
        total = torch.stack([(g[s] * g[s]).sum() for g in grads.values()]).sum().sqrt()
        assert_close(row[s, MetricName.GRAD_NORM], total, rtol=_FP32_ULP, atol=0.0)
        v_in = _norm(state.v["blocks.0.mlp.W_in"][s])
        assert_close(row[s, MetricName.VHAT_NORM_W_IN], v_in, rtol=0.0, atol=0.0)
        g_in = _norm(grads["blocks.0.mlp.W_in"][s])
        # one fp32 ulp: the norm sums in a thread-count dependent order (measured 6.6e-8 relative)
        assert_close(
            row[s, MetricName.C_EFF_W_IN],
            g_in / (v_in.sqrt() + 1e-12),
            rtol=_FP32_ULP,
            atol=0.0,
        )


def test_no_memorized_gradient_before_memorized() -> None:
    state, _ = _recorded()
    assert torch.equal(state.static_row[:, MetricName.GRAD_COS_SIM_MEM], torch.zeros(len(_SEEDS)))
    assert all(not mg.any() for mg in state.mem_grad.values())
