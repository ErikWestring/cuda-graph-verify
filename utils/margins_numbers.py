"""Print every number quoted in docs/theory/margins.md, from the real functions.

CPU only, about a minute. Sections: [policy] constants, [s2] the four real S2 op cases of
nanda-113 (build_op_cases, CPU device), [s4] one real S4 step (probe seed 100, step 1, CPU trainer as
the eager reference), [pair] the pair-bound multiplier. Run from the repo root:

    PYTHONSAFEPATH=1 .venv/bin/python -I utils/margins_numbers.py
"""

import math
from pathlib import Path

import numpy as np
import torch

from cgeval.adapters.config import load_config
from cgeval.app.registry import build_backend, build_fp64_reference
from cgeval.app.stages._s4_kink import _Forward, flip_allowance
from cgeval.app.stages.s4_one_step import _np64
from cgeval.core.numerics.arbiter import fp64_arbiter
from cgeval.core.numerics.arbiter_floor import step_floors
from cgeval.core.numerics.margins import MarginPolicy, OpKind
from cgeval.core.numerics.op_harness import build_op_cases, check_op_case
from cgeval.core.oracle_model import make_oracle
from cgeval.core.ports import BackendName, TrainState
from cgeval.core.spec import RunSpec, SeedPlan
from cgeval.core.step_repeat import named_tensors
from cgeval.core.task import make_split

_CONFIG = Path("configs/nanda-113.toml")
_PROBE_SEED = 100  # first probe seed of SeedPlan.of(8)
_MEASURED_WORST = {"loss": 0.42, "logits": 5.9, "grad": 19.0, "param": 66.0}  # margins.py:88-90


def _ulp32(x: float) -> float:
    return float(np.spacing(np.float32(abs(x))))


def _policy(p: MarginPolicy) -> None:
    u = p.unit_roundoff
    print(f"[policy] u={u:.4e} ulp32(1)={_ulp32(1.0):.4e} alpha={p.alpha}")
    for name, k in _MEASURED_WORST.items():
        kk = getattr(p, f"arbiter_k_{name}")
        print(f"[policy] k_{name}={kk} measured_worst={k} headroom={kk / k:.2f}x")


def _s2(spec: RunSpec, p: MarginPolicy) -> None:
    u = p.unit_roundoff
    m, o = spec.model, spec.optim
    print(f"[s2] lam(128, M=8192)={p.lam(128, 8192):.4f} lam(128, M=1e6)={p.lam(128, 10**6):.4f}")
    print(
        f"[s2] d_head={m.d_head} n_ctx={m.n_ctx} n_train={len(make_split(m.p, spec.train_fraction, 500).train_inputs)}"
    )
    for case in build_op_cases(m, o, p, "cpu"):
        mg, n, big_m = case.margin, case.margin.n, case.oracle.size
        line = f"[s2] {case.name}: kind={mg.kind.value} n={n} M={big_m} shape={case.oracle.shape}"
        if mg.kind is OpKind.INNER_PRODUCT:
            prob_c = min(2 * mg.lam * math.sqrt(n) * u, 2 * p.gamma(n))
            line += (
                f" lam={mg.lam:.4f} gamma={p.gamma(n):.4e} 2lam*sqrt(n)={2 * mg.lam * math.sqrt(n):.2f}u"
                f" 2gamma={2 * p.gamma(n) / u:.4f}u prob_coef={prob_c / u:.2f}u={prob_c:.4e}"
                f" det_coef={2 * p.gamma(n):.4e} max_prob_abs={mg.probabilistic.max():.4e}"
            )
        elif mg.kind is OpKind.SOFTMAX:
            cf = p.softmax_c_f(n)
            line += f" c_f={cf} c_f*u={cf * u:.4e} max_margin={mg.probabilistic.max():.4e}"
        else:
            scale = mg.probabilistic.max() / (2 * p.adamw_flops_k * u)
            line += (
                f" max|p0|={scale:.4f} 2ku={2 * p.adamw_flops_k * u:.4e} margin={mg.probabilistic.max():.4e}"
                f" =ulps_of_max|p0|:{mg.probabilistic.max() / _ulp32(scale):.1f}"
            )
        print(line)
        c = check_op_case(case, p)
        print(
            f"[s2]   cpu measured/margin={c.measured_max_rel:.4f} noise_ratio={c.noise_ratio:.2f}"
            f" bug_min/margin={c.bug_effect_min_rel:.3e} outcome={c.outcome.value}"
        )


def _s4(spec: RunSpec, p: MarginPolicy) -> None:
    split_seed = SeedPlan.of(spec.n_seeds).split
    model = make_oracle(spec.model, _PROBE_SEED)
    params = {k: q.detach().clone() for k, q in model.named_parameters()}
    zeros = {k: torch.zeros_like(q) for k, q in params.items()}
    state = TrainState(params, zeros, {k: z.clone() for k, z in zeros.items()}, 0)
    ref64 = build_fp64_reference(spec, split_seed).step_from(state)
    eager = build_backend(BackendName.CPU, spec, split_seed).step_from(state)
    flip = flip_allowance(spec, split_seed, state, p)
    r = {name: _np64(t) for name, t in named_tensors(ref64).items()}
    stepped = {n: v for n, v in r.items() if not n.startswith("adam_")}
    floors = step_floors(stepped, spec.optim.lr, p, flip)
    g_max = max(float(np.abs(v).max()) for k, v in r.items() if k.startswith("grad."))
    p_max = max(float(np.abs(v).max()) for k, v in r.items() if k.startswith("param."))
    print(
        f"[s4] seed={_PROBE_SEED} step=1 loss={float(r['loss'][0]):.4f} ln(p)={math.log(spec.model.p):.4f}"
        f" max|logits|={np.abs(r['logits']).max():.4f} g_max={g_max:.4e} p_max={p_max:.4f}"
    )
    print(
        f"[s4] ulp(loss)={_ulp32(float(r['loss'][0])):.4e} ulp(logits)={_ulp32(np.abs(r['logits']).max()):.4e}"
        f" ulp(g_max)={_ulp32(g_max):.4e} ulp(p_max)={_ulp32(p_max):.4e}"
        f" noise_thresh={p.arbiter_noise_grad_ulps * _ulp32(g_max):.4e} adam_allow={p.arbiter_adam_lr_factor * spec.optim.lr:.1e}"
    )
    n_flip = sum(int(v.max() > 0) for v in flip.values())
    print(
        f"[s4] flip: grad_tensors_with_flip={n_flip}/{len(flip)} max_flip={max(float(v.max()) for v in flip.values()):.4e}"
    )
    e = named_tensors(eager)
    fct = p.arbiter_factor
    for name in ("loss", "logits", "grad.unembed.W_U", "param.unembed.W_U"):
        ev = e[name].detach().cpu().to(torch.float32).numpy()
        chk = fp64_arbiter(
            where=(1, _PROBE_SEED, name), fast=ev, eager=ev, ref64=r[name], floor=floors[name]
        )
        f_min = floors[name].min()
        print(
            f"[s4] {name}: floor_min={f_min:.4e} floor_max={floors[name].max():.4e} N={chk.err_eager:.4e}"
            f" fp64_bound={fct * chk.err_eager + f_min:.4e} pair_bound={2 * fct * chk.err_eager + f_min:.4e}"
        )
    _kink(spec, split_seed, state, p)
    _skip_update(r, floors, params, p, spec.optim.lr)


def _kink(spec: RunSpec, split_seed: int, state: TrainState, p: MarginPolicy) -> None:
    """The gate-flip threshold tau and how many train samples have a gate within it."""
    split = make_split(spec.model.p, spec.train_fraction, split_seed)
    model = make_oracle(spec.model, 0, "cpu").double()
    with torch.no_grad():
        for name, q in model.named_parameters():
            q.copy_(state.params[name].double())
    run = _Forward(model, split.train_inputs, split.train_labels)
    top = run.max_abs_pre()
    tau = p.arbiter_kink_ulps * _ulp32(top)
    near = int((run.min_abs_pre() < tau).sum())
    print(
        f"[s4] kink: max|pre|={top:.4f} ulp={_ulp32(top):.4e} tau={tau:.4e} near_rows={near}/{len(split.train_inputs)}"
    )


def _skip_update(
    r: dict[str, np.ndarray],
    floors: dict[str, np.ndarray],
    params: dict[str, torch.Tensor],
    p: MarginPolicy,
    lr: float,
) -> None:
    """How many param tensors a trainer that never applies the update would pass (code finding)."""
    allow = lr  # the floor of an element with the Adam allowance exceeds lr (it is 2 lr + k ulps)
    total = with_allow = passed = n_param = 0
    for name in (n for n in r if n.startswith("param.")):
        stale = params[name[len("param.") :]].numpy().astype(np.float32)
        chk = fp64_arbiter(
            where=(1, _PROBE_SEED, name),
            fast=stale,
            eager=r[name].astype(np.float32),
            ref64=r[name],
            floor=floors[name],
        )
        total, with_allow = (
            total + floors[name].size,
            with_allow + int((floors[name] > allow).sum()),
        )
        n_param, passed = n_param + 1, passed + int(chk.passed)
    print(
        f"[s4] param elements with Adam allowance={with_allow}/{total};"
        f" skip-update trainer passes {passed}/{n_param} param tensors"
    )


def main() -> None:
    torch.set_num_threads(4)
    spec = load_config(_CONFIG).to_spec()
    p = MarginPolicy()
    _policy(p)
    _s2(spec, p)
    _s4(spec, p)
    print(f"[pair] multiplier on N = 2*factor = {2 * p.arbiter_factor}")


if __name__ == "__main__":
    main()
