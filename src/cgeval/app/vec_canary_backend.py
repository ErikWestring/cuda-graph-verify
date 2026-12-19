"""VectorizedCanaryBackend: a second, identical vectorized trainer that planted faults go into.

The class, ``capture_graphs`` and ``capture_vec_graphs`` are copies of ``VectorizedBackend``,
``_src_vec_capture.capture_graphs`` and ``vec_graphs.capture_vec_graphs``, each line unchanged but
for the hook calls into ``vec_canary_faults``. With ``fault=None`` every hook returns its
input, so the run is bit-identical to the normal trainer; one ``VecFault`` member plants one fault.
The normal trainer is never edited.
"""

# pyright: reportPrivateUsage=false
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch.func import vmap

from cgeval.adapters._src_vec_capture import (
    VecState,
    _record_fft,
    _warmup_and_restore,
    build_vec_state,
)
from cgeval.adapters.backends.vectorized import VEC_MATMUL, _train_state
from cgeval.adapters.source_config import ExperimentConfig
from cgeval.adapters.sync_guard import ForbidHostSync
from cgeval.adapters.vec_graphs import VecGraphs
from cgeval.app import vec_canary_faults as faults
from cgeval.core.arithmetic import ArithmeticKey, Device, Impl
from cgeval.core.errors import UnknownBackendError
from cgeval.core.metrics import MetricName
from cgeval.core.phase_fsm import phase_onsets
from cgeval.core.planted_bugs import VecFault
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
from cgeval.core.source_api import (
    adamw_step,
    batched_eval_fn,
    batched_grad_fn,
    record_grad_metrics,
    record_weight_metrics,
    select_forward,
)
from cgeval.core.spec import RunSpec

__all__ = ["VectorizedCanaryBackend", "capture_graphs", "capture_vec_graphs"]

_DEVICE = "cuda"
_MAX_SEEDS = 64
_SCHEDULED = (VecFault.SCHEDULED_LR_CONTROL, VecFault.FROZEN_LR)


def capture_graphs(
    vst: VecState, cfg: ExperimentConfig, fault: VecFault | None, fs: faults.FaultState
) -> tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph | None]:
    """Capture the full and light graphs, with ``fault`` planted."""
    forward = faults.faulted_forward(select_forward(cfg.model.n_layers), fault)
    batched_grad = faults.faulted_grad(batched_grad_fn(forward), fault, fs)
    batched_eval = batched_eval_fn(forward)
    adamw = faults.faulted_adamw(adamw_step, fault, fs.delta)
    _warmup_and_restore(vst, batched_grad, batched_eval, cfg)
    fs.reset()

    g_full = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_full):
        vst.fsm.tick()
        grads, (train_losses, train_accs) = batched_grad(vst.params, vst.train_x, vst.train_y)
        with torch.no_grad():
            adamw(vst, grads)
            te_losses, te_accs = batched_eval(vst.params, vst.test_x, vst.test_y)
            vst.fsm.update(train_accs, te_accs, train_losses)
            row = vst.static_row
            row[:, 0].copy_(train_losses)
            row[:, 1].copy_(train_accs)
            row[:, 2].copy_(te_losses)
            row[:, 3].copy_(te_accs)
            row[:, 4].copy_(vst.fsm.phase_code)
            row[:, 5].copy_(vst.fsm.wd_mult)
            record_weight_metrics(vst)
            record_grad_metrics(vst, grads)
            _record_fft(vst)
    vst.grad_W_in_ref = grads["blocks.0.mlp.W_in"].detach()

    if cfg.logging.metrics_every <= 1:
        return g_full, None

    g_light = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_light, pool=g_full.pool()):
        vst.fsm.tick()
        grads, _ = batched_grad(vst.params, vst.train_x, vst.train_y)
        with torch.no_grad():
            adamw(vst, grads)
    return g_full, g_light


def capture_vec_graphs(
    config: ExperimentConfig,
    seeds: list[int],
    device: str,
    fault: VecFault | None,
    fs: faults.FaultState,
) -> VecGraphs:
    """Build the batched state for ``seeds`` and capture its two graphs, with ``fault`` planted."""
    state = build_vec_state(config, len(seeds), device, seeds)
    faults.apply_global_flags(fault)
    if fault in _SCHEDULED:
        fs.lr_live = state.lr
    if fault is VecFault.FROZEN_LR:
        # the fault: lr is a Python float at capture, so schedule updates are lost
        object.__setattr__(state, "lr", float(state.lr))
    full, light = capture_graphs(state, config, fault, fs)
    torch.cuda.synchronize()
    faults.load_after_capture(state, fault)
    return VecGraphs(state, full, light, config.logging.metrics_every)


@dataclass(frozen=True)
class _Window:
    """One step's place in the replay window, for the hooks that act around a replay."""

    step: int
    n_steps: int


class VectorizedCanaryBackend:
    """All seeds of a run train together in one captured step, with an optional planted fault."""

    def __init__(
        self,
        name: BackendName,
        spec: RunSpec,
        split_seed: int,
        fault: VecFault | None = None,
    ) -> None:
        """Bind the run spec, the seed of the train/test split and the fault to plant."""
        if name is not BackendName.VECTORIZED:
            raise UnknownBackendError(f"{name} is not the vectorized backend")
        self.name: BackendName = name
        self._spec = spec
        self._split_seed = split_seed
        self._fault = fault
        self.fault_state = faults.FaultState()

    def capabilities(self) -> Capabilities:
        """The fastmath arithmetic vmapped over seeds; the host syncs once, at the run's end."""
        key = ArithmeticKey(Impl.FASTMATH, Device.CUDA, VEC_MATMUL)
        return Capabilities(key, Role.UNDER_TEST, _MAX_SEEDS, self._spec.n_steps)

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        """Replay the captured step for every seed at once, stream its windows, return the run."""
        start_s = time.perf_counter()
        spec = self._spec
        self.fault_state = faults.FaultState(delta=self._delta())
        precision = torch.get_float32_matmul_precision()
        deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            with faults.restored_backend_flags():
                capture_start_s = time.perf_counter()
                graphs = capture_vec_graphs(
                    self._config(spec.n_steps),
                    list(seeds),
                    _DEVICE,
                    self._fault,
                    self.fault_state,
                )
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
            faults.faulted_adamw(adamw_step, self._fault, self._delta())(vst, grads)
        after = _train_state(vst.params, vst.m, vst.v, 0, state.step + 1)
        probe_grads = {k: g[0].detach().cpu().clone() for k, g in grads.items()}
        loss_cpu = loss[0].detach().cpu().clone()
        return StepProbe(loss_cpu, logits, probe_grads, after.params, after.adam_m, after.adam_v)

    def _delta(self) -> float:
        if self._fault is not VecFault.NEAR_THRESHOLD_MATH:
            return 0.0
        return faults.near_threshold_delta(self._spec)

    def _config(self, n_steps: int) -> ExperimentConfig:
        config = ExperimentConfig.from_run_spec(self._spec, self._split_seed, VEC_MATMUL.value)
        training = config.training.model_copy(update={"total_steps": n_steps})
        return config.model_copy(update={"training": training})

    def _replay(self, graphs: VecGraphs) -> NDArray[np.float32]:
        """Replay every step with no host sync; return ``[seed, row, metric]`` at the cadence."""
        st = graphs.state
        row = 0
        n_steps = self._spec.n_steps
        with ForbidHostSync():
            for step in range(n_steps):
                self._before_replay(graphs, _Window(step, n_steps))
                is_full = graphs.replay(step)
                self._after_replay(graphs, is_full)
                if is_full:
                    st.metrics_storage[row].copy_(st.static_row)
                    row += 1
        torch.cuda.synchronize()
        return st.metrics_storage[:row].permute(1, 0, 2).contiguous().cpu().numpy()

    def _before_replay(self, graphs: VecGraphs, window: _Window) -> None:
        """The faults that act before a replay: the lr schedule."""
        fs = self.fault_state
        if self._fault in _SCHEDULED and fs.lr_live is not None:
            decay = 1.0 - window.step / (2 * window.n_steps)
            fs.lr_live.fill_(self._spec.optim.lr * decay)

    def _after_replay(self, graphs: VecGraphs, is_full: bool) -> None:
        """The faults that act after a replay: a read inside the window."""
        fs, st = self.fault_state, graphs.state
        if self._fault is VecFault.HOST_SYNC_IN_WINDOW:
            _ = st.static_row[0, 0].item()
        if fs.noise_probe is not None:
            fs.noise_log.append(fs.noise_probe.clone())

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
