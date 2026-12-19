"""VectorizedBackend: the source's vmapped fastmath trainer, N seeds in one CUDA graph.

``build_vec_state`` and ``capture_graphs`` are ``adapters/_src_vec_capture``; the forward, the
vmapped gradient and the in-place AdamW step are ``core/_src_vectorized``, all code-identical to the
reference trainer. All seeds train together, so the arithmetic is the FASTMATH implementation, not
the oracle. ``MetricName`` is the source's column order, so the row maps one to one.
"""

import time
from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from torch.func import vmap

from cgeval.adapters._src_vec_capture import build_vec_state
from cgeval.adapters.source_config import ExperimentConfig
from cgeval.adapters.vec_graphs import VecGraphs, capture_vec_graphs
from cgeval.core.arithmetic import ArithmeticKey, Device, Impl, MatmulPrecision
from cgeval.core.errors import UnknownBackendError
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
from cgeval.core.source_api import adamw_step, batched_grad_fn, select_forward
from cgeval.core.spec import RunSpec

__all__ = ["VEC_MATMUL", "VectorizedBackend"]

_DEVICE = "cuda"
_MAX_SEEDS = 64
VEC_MATMUL = MatmulPrecision.FP32  # the canary copy of this trainer uses it too


class VectorizedBackend:
    """All seeds of a run train together in one captured step."""

    def __init__(self, name: BackendName, spec: RunSpec, split_seed: int) -> None:
        """Bind the run spec and the seed of the train/test split."""
        if name is not BackendName.VECTORIZED:
            raise UnknownBackendError(f"{name} is not the vectorized backend")
        self.name: BackendName = name
        self._spec = spec
        self._split_seed = split_seed

    def capabilities(self) -> Capabilities:
        """The fastmath arithmetic vmapped over seeds; the host syncs once, at the run's end."""
        key = ArithmeticKey(Impl.FASTMATH, Device.CUDA, VEC_MATMUL)
        return Capabilities(key, Role.UNDER_TEST, _MAX_SEEDS, self._spec.n_steps)

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:  # gpu-only
        """Replay the captured step for every seed at once, stream its windows, return the run."""
        start_s = time.perf_counter()
        spec = self._spec
        precision = torch.get_float32_matmul_precision()
        deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            capture_start_s = time.perf_counter()
            graphs = self.capture(seeds)
            setup_s = time.perf_counter() - capture_start_s
            values = self._replay(graphs)
        finally:
            torch.set_float32_matmul_precision(precision)
            torch.use_deterministic_algorithms(deterministic)
        every = spec.metrics_every_steps
        steps = np.arange(every, every * values.shape[1] + 1, every, dtype=np.int64)
        self._flush(sink, tuple(seeds), steps, values)
        st = graphs.state
        finals = {
            seed: _train_state(st.params, st.m, st.v, i, spec.n_steps)
            for i, seed in enumerate(seeds)
        }
        codes = values[:, :, MetricName.PHASE_CODE].astype(np.int64)
        return RunResult(
            backend=self.name,
            key=self.capabilities().arithmetic,
            spec_digest=spec.digest(),
            seeds=tuple(seeds),
            metrics=MetricWindow(tuple(seeds), steps, values),
            final_states=finals,
            phases=phase_onsets(steps, codes),
            wall_s=time.perf_counter() - start_s,
            setup_s=setup_s,
        )

    def capture(self, seeds: Sequence[int]) -> VecGraphs:  # gpu-only
        """Capture the run's training step for all ``seeds`` at once."""
        return capture_vec_graphs(self._config(self._spec.n_steps), list(seeds), _DEVICE)

    def step_from(self, state: TrainState) -> StepProbe:
        """Load ``state`` into a one-seed batch and run one vmapped step, off the graph.

        The step is the source's own pieces called eagerly: the vmapped gradient, then the in-place
        AdamW step. The gradient is the vmapped function's, not recovered from the moments.
        """
        config = self._config(1)
        vst = build_vec_state(config, 1, _DEVICE, [0])
        with torch.no_grad():
            for key, p in vst.params.items():
                p.copy_(state.params[key][None])
                vst.m[key].copy_(state.adam_m[key][None])
                vst.v[key].copy_(state.adam_v[key][None])
            vst.step_t.fill_(float(state.step))
        forward = select_forward(config.model.n_layers)
        grads, (loss, _) = batched_grad_fn(forward)(vst.params, vst.train_x, vst.train_y)
        logits = vmap(forward, in_dims=(0, None))(vst.params, vst.train_x)[0].detach().cpu()
        with torch.no_grad():
            adamw_step(vst, grads)
        after = _train_state(vst.params, vst.m, vst.v, 0, state.step + 1)
        probe_grads = {k: g[0].detach().cpu().clone() for k, g in grads.items()}
        loss_cpu = loss[0].detach().cpu().clone()
        return StepProbe(loss_cpu, logits, probe_grads, after.params, after.adam_m, after.adam_v)

    def _config(self, n_steps: int) -> ExperimentConfig:
        config = ExperimentConfig.from_run_spec(self._spec, self._split_seed, VEC_MATMUL.value)
        training = config.training.model_copy(update={"total_steps": n_steps})
        return config.model_copy(update={"training": training})

    def _replay(self, graphs: VecGraphs) -> NDArray[np.float32]:  # gpu-only
        """Replay all steps with no host sync; return ``[seed, row, metric]`` at the cadence."""
        rows = self.replay_window(graphs)
        torch.cuda.synchronize()
        return graphs.state.metrics_storage[:rows].permute(1, 0, 2).contiguous().cpu().numpy()

    def replay_window(self, graphs: VecGraphs) -> int:  # gpu-only
        """The metric window: replay and copy metric rows on the device; return the row count."""
        st = graphs.state
        row = 0
        for step in range(self._spec.n_steps):
            if graphs.replay(step):
                st.metrics_storage[row].copy_(st.static_row)
                row += 1
        return row

    def _flush(
        self,
        sink: MetricSink,
        seeds: tuple[int, ...],
        steps: NDArray[np.int64],
        values: NDArray[np.float32],
    ) -> None:
        per_flush = self._spec.flush_every_steps // self._spec.metrics_every_steps
        for lo in range(0, len(steps), per_flush):
            hi = lo + per_flush
            sink.write(MetricWindow(seeds, steps[lo:hi], values[:, lo:hi]))


def _train_state(
    params: dict[str, torch.Tensor],
    m: dict[str, torch.Tensor],
    v: dict[str, torch.Tensor],
    seed_index: int,
    step: int,
) -> TrainState:
    def take(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: t[seed_index].detach().cpu().clone() for k, t in tensors.items()}

    return TrainState(take(params), take(m), take(v), step)
