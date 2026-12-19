"""CudaGraphBackend: the source's single-seed CUDA-graph trainer behind the ``TrainerBackend`` port.

``build_state``, ``warmup_and_restore`` and ``capture_graph`` are ``adapters/_src_capture``,
code-identical to the reference trainer: the oracle forward, backward and ``torch.optim.AdamW``
step, the weight and gradient metrics and the phase machine all replay as one graph. This class
binds a lane (matmul precision, role), replays the full graph once per step with no host sync, and
maps the source's 39-column row onto ``MetricName`` by name. ``gen_gap`` has no counterpart and is
dropped. The graph's ``grad_cos_sim`` is the cosine to the previous step's gradient, not to the
memorized gradient, so ``GRAD_COS_SIM_MEM`` is NaN on this backend and stages must skip it.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np
import torch
from numpy.typing import NDArray
from transformer_lens import HookedTransformer

from cgeval.adapters._src_capture import (
    FIELD_NAMES as SOURCE_FIELDS,
)
from cgeval.adapters._src_capture import GraphState
from cgeval.adapters.async_io import replay_async
from cgeval.adapters.backends._eager_probe import train_state
from cgeval.adapters.graph_capture import CapturedStep, capture_step
from cgeval.adapters.source_config import ExperimentConfig
from cgeval.core.arithmetic import ArithmeticKey, Device, Impl, MatmulPrecision
from cgeval.core.errors import BackendError, UnknownBackendError
from cgeval.core.metrics import MetricName
from cgeval.core.phase_fsm import phase_onsets
from cgeval.core.ports import (
    BackendName,
    Capabilities,
    MetricSink,
    MetricWindow,
    Role,
    RunResult,
    StepProbe,
    TrainState,
)
from cgeval.core.spec import RunSpec

__all__ = ["CUDAGRAPH_LANES", "CudaGraphBackend", "source_columns"]


@dataclass(frozen=True)
class _Lane:
    matmul: MatmulPrecision
    role: Role


CUDAGRAPH_LANES: dict[BackendName, _Lane] = {
    BackendName.CUDAGRAPH: _Lane(MatmulPrecision.FP32, Role.UNDER_TEST),
    BackendName.CUDAGRAPH_ASYNC: _Lane(MatmulPrecision.FP32, Role.UNDER_TEST),
    BackendName.CUDAGRAPH_TF32: _Lane(MatmulPrecision.TF32, Role.CHARACTERISED),
}

_RENAMED: dict[MetricName, str] = {MetricName.TOTAL_PARAM_NORM: "param_norm"}
_NOT_RECORDED = frozenset({MetricName.GRAD_COS_SIM_MEM})
_DEVICE = "cuda"


@cache
def source_columns() -> tuple[int | None, ...]:
    """Each ``MetricName``'s column in the source row, ``None`` if not recorded."""
    lowered = {name.lower(): i for i, name in enumerate(SOURCE_FIELDS)}
    columns: list[int | None] = []
    for metric in MetricName:
        if metric in _NOT_RECORDED:
            columns.append(None)
            continue
        source_name = _RENAMED.get(metric, metric.name.lower())
        if source_name not in lowered:
            raise BackendError(f"{metric.name} has no column in the source row")
        columns.append(lowered[source_name])
    return tuple(columns)


class CudaGraphBackend:
    """One class for every CUDA-graph lane; the lane table decides precision and role."""

    def __init__(self, name: BackendName, spec: RunSpec, split_seed: int) -> None:
        """Bind ``name``'s lane, the run spec and the seed of the train/test split."""
        if name not in CUDAGRAPH_LANES:
            raise UnknownBackendError(
                f"{name} is not a cudagraph trainer: {sorted(CUDAGRAPH_LANES)}"
            )
        self.name: BackendName = name
        self._spec = spec
        self._lane = CUDAGRAPH_LANES[name]
        self._split_seed = split_seed

    def capabilities(self) -> Capabilities:
        """The oracle captured as one graph; not bitwise with eager (4090), so its own key."""
        key = ArithmeticKey(Impl.ORACLE_GRAPH_CAPTURE, Device.CUDA, self._lane.matmul)
        return Capabilities(key, self._lane.role, 1, self._spec.n_steps, grads_measured=False)

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        """Replay each seed's graph every step, stream its windows to ``sink``, return the run."""
        start_s = time.perf_counter()
        every = self._spec.metrics_every_steps
        steps = np.arange(every, self._spec.n_steps + 1, every, dtype=np.int64)
        rows: list[NDArray[np.float32]] = []
        finals: dict[int, TrainState] = {}
        setup_s = 0.0
        for seed in seeds:
            seed_rows, finals[seed], capture_s = self._train_seed(seed)
            setup_s += capture_s
            self._flush(sink, seed, steps, seed_rows)
            rows.append(seed_rows)
        values = np.stack(rows)
        codes = values[:, :, MetricName.PHASE_CODE].astype(np.int64)
        return RunResult(
            backend=self.name,
            key=self.capabilities().arithmetic,
            spec_digest=self._spec.digest(),
            seeds=tuple(seeds),
            metrics=MetricWindow(tuple(seeds), steps, values, unrecorded=_NOT_RECORDED),
            final_states=finals,
            phases=phase_onsets(steps, codes),
            wall_s=time.perf_counter() - start_s,
            setup_s=setup_s,
        )

    def step_from(self, state: TrainState) -> StepProbe:
        """Load ``state`` into a captured graph, replay one step, return it as CPU tensors.

        The graph does not expose gradients or logits. The gradient is recovered from the first
        moment, ``(m_after - beta1 * m_before) / (1 - beta1)``, so it carries the fp32 rounding of
        that update; the logits come from the model's forward on the loaded parameters.
        """
        captured = capture_step(self._config(1), 0, _DEVICE)
        st = captured.state
        model = _hooked(st)
        with torch.no_grad():
            for key, p in model.named_parameters():
                p.copy_(state.params[key])
                moments = st.optimizer.state[p]
                moments["exp_avg"].copy_(state.adam_m[key])
                moments["exp_avg_sq"].copy_(state.adam_v[key])
                moments["step"].fill_(float(state.step))
            logits = model(st.train_in)[:, -1, :].detach().cpu()
        captured.graph.replay()
        torch.cuda.synchronize()
        after = train_state(model, st.optimizer, state.step + 1)
        beta1 = self._spec.optim.beta1
        grads = {
            k: (after.adam_m[k] - beta1 * state.adam_m[k]) / (1.0 - beta1) for k in after.params
        }
        loss = st.static_flat[SOURCE_FIELDS.index("train_loss")].detach().cpu().clone()
        return StepProbe(loss, logits, grads, after.params, after.adam_m, after.adam_v)

    def _config(self, n_steps: int) -> ExperimentConfig:
        spec = self._spec
        config = ExperimentConfig.from_run_spec(spec, self._split_seed, self._lane.matmul.value)
        training = config.training.model_copy(update={"total_steps": n_steps})
        return config.model_copy(update={"training": training})

    def _train_seed(self, seed: int) -> tuple[NDArray[np.float32], TrainState, float]:
        spec = self._spec
        precision = torch.get_float32_matmul_precision()
        deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            capture_start_s = time.perf_counter()
            captured = self.capture(seed)
            capture_s = time.perf_counter() - capture_start_s
            if self.name is BackendName.CUDAGRAPH_ASYNC:
                every, flush = spec.metrics_every_steps, spec.flush_every_steps
                sampled = replay_async(captured, spec.n_steps, every, flush)
            else:
                sampled = self._replay(captured)
            final = train_state(_hooked(captured.state), captured.state.optimizer, spec.n_steps)
        finally:
            torch.set_float32_matmul_precision(precision)
            torch.use_deterministic_algorithms(deterministic)
        return _metric_rows(sampled), final, capture_s

    def _replay(self, captured: CapturedStep) -> NDArray[np.float32]:
        """Replay all steps with no host sync; return the rows at the metrics cadence."""
        self.replay_window(captured)
        torch.cuda.synchronize()
        every = self._spec.metrics_every_steps
        return captured.state.metrics_storage[every - 1 :: every].cpu().numpy()

    def capture(self, seed: int) -> CapturedStep:
        """Capture the run's training step as one graph for ``seed``."""
        return capture_step(self._config(self._spec.n_steps), seed, _DEVICE)

    def replay_window(self, captured: CapturedStep) -> None:
        """The metric window: replay and copy each step's row on the device, no host access."""
        st = captured.state
        for step in range(self._spec.n_steps):
            if captured.replay(step):
                st.metrics_storage[step].copy_(st.static_flat)

    def _flush(
        self, sink: MetricSink, seed: int, steps: NDArray[np.int64], rows: NDArray[np.float32]
    ) -> None:
        per_flush = self._spec.flush_every_steps // self._spec.metrics_every_steps
        for lo in range(0, len(steps), per_flush):
            hi = lo + per_flush
            sink.write(MetricWindow((seed,), steps[lo:hi], rows[None, lo:hi]))


def _hooked(st: GraphState) -> HookedTransformer:
    if not isinstance(st.model, HookedTransformer):
        raise BackendError(f"captured model is {type(st.model).__name__}, not HookedTransformer")
    return st.model


def _metric_rows(sampled: NDArray[np.float32]) -> NDArray[np.float32]:
    """Reorder the source's columns into ``MetricName`` order; unrecorded columns are NaN."""
    rows = np.full((len(sampled), len(MetricName)), np.nan, dtype=np.float32)
    for metric, column in zip(MetricName, source_columns(), strict=True):
        if column is not None:
            rows[:, metric] = sampled[:, column]
    return rows
