"""S4: is one step of the lane as accurate as the eager reference, and does it match every lane?

Besides the fp64 grading below, every other lane steps from the same pre-step state and the pair
is graded by ``pair_arbiter`` (bound 2 * factor * noise of the eager reference + floor). The
reference lane's own fp64 half cannot fail (it is the anchor); only its pair rows can.

For each probe seed the reference backend walks the training trajectory; at every check step the
pre-step state is handed to the lane, to the reference and to the fp64 reference, and the fp64
arbiter grades loss, logits, gradients, post-step parameters and AdamW moments (ADR-0002
point 6). Check steps beyond the run length are dropped. The steps run from the first update to
well past the grokking transition, so the later phases are graded too. The verdict value is the
worst per-element ``err_fast / bound``.
"""

import time
from collections.abc import Mapping, Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from cgeval.app.eval_train import TrainContext
from cgeval.app.stages._lanes import excused_roles, reference_on
from cgeval.app.stages._s4_kink import flip_allowance
from cgeval.core.arithmetic import Device
from cgeval.core.errors import CgevalError
from cgeval.core.numerics.arbiter import ArbiterCheck, fp64_arbiter, pair_arbiter
from cgeval.core.numerics.arbiter_floor import moment_floors, step_floors
from cgeval.core.numerics.margins import MarginPolicy
from cgeval.core.oracle_model import make_oracle
from cgeval.core.ports import BackendName, Role, StepProbe, TrainerBackend, TrainState
from cgeval.core.step_repeat import first_difference, named_tensors, snapshot
from cgeval.core.verdicts import Stage, StageVerdict, Verdict

__all__ = ["CHECK_STEPS", "run_s4"]

CHECK_STEPS: tuple[int, ...] = (1, 2, 10, 100, 1000, 5000, 12000, 24000)


def _initial_state(ctx: TrainContext, seed: int) -> TrainState:
    model = make_oracle(ctx.spec.model, seed)
    params = {k: p.detach().clone() for k, p in model.named_parameters()}
    zeros = {k: torch.zeros_like(p) for k, p in params.items()}
    return TrainState(params, zeros, {k: z.clone() for k, z in zeros.items()}, 0)


def _states_before(
    ref: TrainerBackend, state: TrainState, check_steps: Sequence[int]
) -> dict[int, TrainState]:
    """The state before each check step, reached by stepping the reference."""
    wanted = set(check_steps)
    found: dict[int, TrainState] = {}
    for step in range(1, max(check_steps) + 1):
        if step in wanted:
            found[step] = state
        probe = ref.step_from(state)
        state = TrainState(probe.params_after, probe.m_after, probe.v_after, step)
    return found


# The reference walk to the check steps is the same for every lane, and it is most of S4's cost.
_WALKS: dict[tuple[str, int, tuple[int, ...]], dict[int, TrainState]] = {}


def _walk(
    ctx: TrainContext, ref: TrainerBackend, seed: int, steps: tuple[int, ...]
) -> dict[int, TrainState]:
    """The pre-step state at each check step of ``seed``, walked once per run."""
    run_id = f"{ctx.spec.digest()}:{ctx.seeds.split}:{ref.name}"
    if any(cached[0] != run_id for cached in _WALKS):
        _WALKS.clear()  # a different run: drop the old walks so the cache stays one run big
    key = (run_id, seed, steps)
    if key not in _WALKS:
        _WALKS[key] = _states_before(ref, _initial_state(ctx, seed), steps)
    return _WALKS[key]


def _graded_names(names: Sequence[str], grads_measured: bool) -> list[str]:
    """The tensors S4 grades; a reconstructed gradient (``grads_measured`` False) is not graded."""
    if grads_measured:
        return list(names)
    return [n for n in names if not n.startswith("grad.")]


def _np32(t: Tensor) -> NDArray[np.float32]:
    return t.detach().cpu().to(torch.float32).numpy()


def _np64(t: Tensor) -> NDArray[np.float64]:
    return t.detach().cpu().to(torch.float64).numpy()


def _floors(
    ctx: TrainContext, state: TrainState, ref64: StepProbe
) -> dict[str, NDArray[np.float64]]:
    """The per-element floors of one step, widened by the gate-flip allowance at ``state``."""
    policy = MarginPolicy()
    flip = flip_allowance(ctx.spec, ctx.seeds.split, state, policy)
    r = {name: _np64(t) for name, t in named_tensors(ref64).items()}
    optim = ctx.spec.optim
    stepped = {n: v for n, v in r.items() if not n.startswith("adam_")}
    floors = step_floors(stepped, optim.lr, policy, flip)
    return floors | moment_floors(r, floors, (optim.beta1, optim.beta2), policy)


def _grade_step(
    probes: tuple[StepProbe, StepProbe, StepProbe],
    where: tuple[int, int, bool],
    floors: dict[str, NDArray[np.float64]],
) -> list[ArbiterCheck]:
    """Grade the lane's probe against fp64; ``where`` is (step, seed, gradient measured)."""
    fast, eager, ref64 = probes
    step, seed, grads_measured = where
    f, e = named_tensors(fast), named_tensors(eager)
    r = {name: _np64(t) for name, t in named_tensors(ref64).items()}
    return [
        fp64_arbiter(
            where=(step, seed, name),
            fast=_np32(f[name]),
            eager=_np32(e[name]),
            ref64=r[name],
            floor=floors[name],
        )
        for name in _graded_names(list(r), grads_measured)
    ]


def _grade_pairs(
    partners: dict[BackendName, StepProbe],
    probes: tuple[StepProbe, StepProbe, StepProbe],
    where: tuple[int, int, bool],
    floors: dict[str, NDArray[np.float64]],
    grads: Mapping[BackendName, bool],
) -> dict[BackendName, list[ArbiterCheck]]:
    """Grade ``lane`` against every other lane at one step: implementation to implementation.

    ``probes`` is (the lane's probe, the eager reference's probe, the fp64 reference's probe);
    ``where`` is (step, seed, whether the lane's gradient is measured).
    """
    fast, eager_probe, ref64 = probes
    f, e = named_tensors(fast), named_tensors(eager_probe)
    r = {name: _np64(t) for name, t in named_tensors(ref64).items()}
    out: dict[BackendName, list[ArbiterCheck]] = {}
    for other, probe in partners.items():
        o = named_tensors(probe)
        names = [
            n for n in _graded_names(list(r), where[2]) if n in _graded_names(list(r), grads[other])
        ]
        out[other] = [
            pair_arbiter(
                where=(where[0], where[1], n),
                lanes=(_np32(f[n]), _np32(o[n])),
                eager=_np32(e[n]),
                ref64=r[n],
                floor=floors[n],
            )
            for n in names
        ]
    return out


def _excused_pairs(
    ctx: TrainContext, lane: BackendName, pairs: dict[BackendName, list[ArbiterCheck]]
) -> list[BackendName]:
    """Failing pairs not blamed on ``lane`` (see ``excused_roles``)."""
    excused = excused_roles(ctx, lane)
    return [
        other
        for other, rows in pairs.items()
        if ctx.backends[other].capabilities().role in excused and not all(c.passed for c in rows)
    ]


def _reference_lane(ctx: TrainContext) -> TrainerBackend:
    """The CPU oracle when the run has one, else the first REFERENCE: never the dict order."""
    on_cpu = reference_on(ctx, Device.CPU)
    if on_cpu is not None:
        return ctx.backends[on_cpu]
    for backend in ctx.backends.values():
        if backend.capabilities().role is Role.REFERENCE:
            return backend
    raise CgevalError("S4 needs a reference backend in the run")


def _repeated_step(lane: TrainerBackend, state: TrainState) -> tuple[StepProbe, str | None]:
    """One step of ``lane``, run twice: the first probe and the first tensor that did not repeat."""
    probe = lane.step_from(state)
    kept = snapshot(probe)
    return probe, first_difference(kept, lane.step_from(state))


def run_s4(ctx: TrainContext, lanes: Sequence[BackendName]) -> list[StageVerdict]:
    """Grade the lane's one-step accuracy at every check step on the probe seeds."""
    (lane,) = lanes
    started = time.monotonic()
    steps = tuple(s for s in CHECK_STEPS if s <= ctx.spec.n_steps)
    fp64 = ctx.step_reference
    if fp64 is None:
        raise CgevalError(
            "S4 needs ctx.step_reference (the fp64 stepper) from the composition root"
        )
    ref = _reference_lane(ctx)
    grads = {n: b.capabilities().grads_measured for n, b in ctx.backends.items()}
    checks: list[ArbiterCheck] = []
    pairs: dict[BackendName, list[ArbiterCheck]] = {}
    unrepeated: list[str] = []
    for seed in ctx.seeds.probe:
        for step, state in _walk(ctx, ref, seed, steps).items():
            fast, differs = _repeated_step(ctx.backends[lane], state)
            if differs:
                unrepeated.append(f"{differs} at step {step}, seed {seed}")
            ref64 = fp64.step_from(state)
            floors = _floors(ctx, state, ref64)
            eager = ref.step_from(state)
            checks += _grade_step((fast, eager, ref64), (step, seed, grads[lane]), floors)
            others = {n: b.step_from(state) for n, b in ctx.backends.items() if n is not lane}
            graded = _grade_pairs(
                others, (fast, eager, ref64), (step, seed, grads[lane]), floors, grads
            )
            for other, rows in graded.items():
                pairs.setdefault(other, []).extend(rows)
    worst = max(c.worst_ratio for c in checks)  # against fp64 only; the pairs are reported apart
    pair_worst = {n.value: max(c.worst_ratio for c in rows) for n, rows in pairs.items()}
    labelled = [("fp64", c) for c in checks] + [
        (f"pair vs {n.value}", c) for n, rows in pairs.items() for c in rows
    ]
    excused = _excused_pairs(ctx, lane, pairs)
    excused_kinds = {f"pair vs {n.value}" for n in excused}
    bad = [(kind, c) for kind, c in labelled if not c.passed and kind not in excused_kinds]
    reason = (
        f"{len(bad)} of {len(labelled)} tensors exceed the arbiter bound, first {bad[0][0]} "
        + f"{bad[0][1].tensor} at step {bad[0][1].step}, seed {bad[0][1].seed}"
        if bad
        else f"{len(checks)} fp64 checks and every pair blamed on this trainer are within the "
        + f"arbiter bound at steps {list(steps)}"
    )
    reason += f"; pair err/bound vs each trainer: {pair_worst}"
    if unrepeated:
        reason = f"step_from is not deterministic, first {unrepeated[0]}; {reason}"
    if excused:
        names = ", ".join(n.value for n in excused)
        reason += f"; over bound but not blamed on this trainer (see partner role): {names}"
    if not grads[lane]:
        reason += "; grad.* not graded (this trainer's gradient is reconstructed, not measured)"
    return [
        StageVerdict(
            stage=Stage.S4_ONE_STEP_FP64,
            backend=lane,
            verdict=Verdict.FAIL if bad or unrepeated else Verdict.PASS,
            measured={
                "worst_err_over_bound": worst,
                "unrepeated_steps": float(len(unrepeated)),
                **{f"pair_vs_{n}_err_over_bound": r for n, r in pair_worst.items()},
            },
            thresholds={
                "worst_err_over_bound": 1.0,
                "unrepeated_steps": 0.0,
                # an excused pair keeps its measured ratio but no limit: its row would read PASS
                **{
                    f"pair_vs_{n}_err_over_bound": 1.0
                    for n in pair_worst
                    if f"pair vs {n}" not in excused_kinds
                },
            },
            reason=reason,
            duration_s=time.monotonic() - started,
        )
    ]
