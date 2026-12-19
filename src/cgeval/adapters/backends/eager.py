"""EagerBackend: the source's eager oracle loop, unchanged, behind the ``TrainerBackend`` port.

``setup_determinism``, ``train_step`` and ``evaluate`` are ``adapters/_src_train_loop``,
code-identical to the reference trainer; the model and optimizer are ``core/oracle_model``. This
class only binds a lane (device, matmul precision, role), loops the steps and fills the metric row.
Columns 0-5 come from the step and the evaluation; the weight and gradient columns come from the
source's in-graph recorders run over a one-seed view of the model, so every backend fills one row
the same way.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from transformer_lens import HookedTransformer

from cgeval.adapters._src_train_loop import (
    StepOutputs,
    evaluate,
    setup_determinism,
    train_step,
)
from cgeval.adapters.backends._checkpoint import (
    Checkpoint,
    CheckpointTimer,
    checkpoint_path,
    load_checkpoint,
    save_checkpoint,
)
from cgeval.adapters.backends._eager_probe import MetricProbe, grad_of, train_state
from cgeval.adapters.env import precision_scope
from cgeval.core.arithmetic import ArithmeticKey, Device, Impl, MatmulPrecision
from cgeval.core.errors import UnknownBackendError
from cgeval.core.metrics import MetricName
from cgeval.core.oracle_model import make_oracle, make_oracle_optimizer, oracle_last_logits
from cgeval.core.phase_fsm import phase_onsets
from cgeval.core.ports import (
    BackendName,
    Capabilities,
    CheckpointPolicy,
    MetricSink,
    MetricWindow,
    Role,
    RunResult,
    StepProbe,
    TrainState,
)
from cgeval.core.spec import RunSpec
from cgeval.core.task import make_split

__all__ = ["EAGER_LANES", "EagerBackend"]


@dataclass(frozen=True)
class _Lane:
    device: Device
    matmul: MatmulPrecision
    role: Role


EAGER_LANES: dict[BackendName, _Lane] = {
    BackendName.CPU: _Lane(Device.CPU, MatmulPrecision.FP32, Role.REFERENCE),
    BackendName.EAGER_GPU: _Lane(Device.CUDA, MatmulPrecision.FP32, Role.REFERENCE),
    BackendName.EAGER_GPU_TF32: _Lane(Device.CUDA, MatmulPrecision.TF32, Role.CHARACTERISED),
}


@dataclass(frozen=True)
class _Determinism:
    """The ``TrainingConfig`` fields ``setup_determinism`` reads; eager lanes are deterministic."""

    matmul_precision: str
    deterministic: bool = True


@dataclass(frozen=True)
class _Data:
    x_train: Tensor
    y_train: Tensor
    x_test: Tensor
    y_test: Tensor


class EagerBackend:
    """One class for every eager lane; the lane table decides device, precision and role."""

    def __init__(
        self,
        name: BackendName,
        spec: RunSpec,
        split_seed: int,
        checkpoint: CheckpointPolicy | None = None,
    ) -> None:
        """Bind ``name``'s lane, the run spec and the seed of the train/test split.

        With a ``checkpoint`` policy each seed saves its state every ``every_s`` seconds and at
        its end, and a later run with the same spec resumes from those files.
        """
        if name not in EAGER_LANES:
            raise UnknownBackendError(f"{name} is not an eager trainer: {sorted(EAGER_LANES)}")
        self._checkpoint = checkpoint
        self.name: BackendName = name
        self._spec = spec
        self._lane = EAGER_LANES[name]
        self._split_seed = split_seed

    def capabilities(self) -> Capabilities:
        """The oracle arithmetic on the lane's device; eager syncs every step."""
        key = ArithmeticKey(Impl.ORACLE, self._lane.device, self._lane.matmul)
        return Capabilities(key, self._lane.role, n_seeds_max=1, host_sync_every_k=None)

    def train(self, seeds: Sequence[int], sink: MetricSink) -> RunResult:
        """Train each seed in turn, stream its metric windows to ``sink``, return the run."""
        start_s = time.perf_counter()
        data = self._data()
        every = self._spec.metrics_every_steps
        steps = np.arange(every, self._spec.n_steps + 1, every, dtype=np.int64)
        rows: list[NDArray[np.float32]] = []
        finals: dict[int, TrainState] = {}
        for seed in seeds:
            seed_rows, finals[seed] = self._train_seed(seed, data)
            self._flush(sink, seed, steps, seed_rows)
            rows.append(seed_rows)
        values = np.stack(rows)
        codes = values[:, :, MetricName.PHASE_CODE].astype(np.int64)
        return RunResult(
            backend=self.name,
            key=self.capabilities().arithmetic,
            spec_digest=self._spec.digest(),
            seeds=tuple(seeds),
            metrics=MetricWindow(tuple(seeds), steps, values),
            final_states=finals,
            phases=phase_onsets(steps, codes),
            wall_s=time.perf_counter() - start_s,
        )

    def step_from(self, state: TrainState) -> StepProbe:
        """Load ``state`` into the oracle, run one full-batch step, return it as CPU tensors."""
        data = self._data()
        with precision_scope():
            setup_determinism(0, _Determinism(self._lane.matmul.value))
            model, optimizer = self._load(state)
            with torch.no_grad():
                logits = oracle_last_logits(model, data.x_train)
            out: StepOutputs = train_step(model, optimizer, data.x_train, data.y_train, None)
            after = train_state(model, optimizer, state.step + 1)
            grads = {k: grad_of(k, p).cpu().clone() for k, p in model.named_parameters()}
        return StepProbe(
            loss=torch.tensor(out.loss, dtype=torch.float32),
            logits=logits.cpu(),
            grads=grads,
            params_after=after.params,
            m_after=after.adam_m,
            v_after=after.adam_v,
        )

    def _data(self) -> _Data:
        model = self._spec.model
        split = make_split(model.p, self._spec.train_fraction, self._split_seed)
        device = self._lane.device.value
        return _Data(
            split.train_inputs.to(device),
            split.train_labels.to(device),
            split.test_inputs.to(device),
            split.test_labels.to(device),
        )

    def _train_seed(self, seed: int, data: _Data) -> tuple[NDArray[np.float32], TrainState]:
        spec = self._spec
        with precision_scope():
            setup_determinism(seed, _Determinism(self._lane.matmul.value))
            model = make_oracle(spec.model, seed, self._lane.device.value)
            optimizer = make_oracle_optimizer(model, spec.optim)
            probe = MetricProbe.create(model, spec.optim)
            rows: list[NDArray[np.float32]] = []
            path = self.checkpoint_file(seed)
            saved = None if path is None else load_checkpoint(path)
            start = 0
            if saved is not None:
                model.load_state_dict(saved.model)
                optimizer.load_state_dict(saved.optimizer)
                probe.load_state(saved.probe)
                rows, start = saved.rows, saved.step
            timer = None if self._checkpoint is None else CheckpointTimer(self._checkpoint.every_s)
            for step in range(start + 1, spec.n_steps + 1):
                out: StepOutputs = train_step(model, optimizer, data.x_train, data.y_train, None)
                probe.tick()
                if step % spec.metrics_every_steps == 0:
                    test: tuple[float, float] = evaluate(model, data.x_test, data.y_test)
                    rows.append(probe.record(model, optimizer, out, test))
                if path is not None and timer is not None and timer.due():
                    model_state = model.state_dict()
                    optim_state = optimizer.state_dict()
                    save_checkpoint(
                        path, Checkpoint(step, list(rows), model_state, optim_state, probe.state())
                    )
            if path is not None:
                path.unlink(missing_ok=True)  # a finished seed must be re-run by a later stage
            return np.stack(rows), train_state(model, optimizer, spec.n_steps)

    def checkpoint_file(self, seed: int) -> Path | None:
        """The checkpoint file for ``seed`` under this spec, or None when checkpointing is off."""
        if self._checkpoint is None:
            return None
        run_key = f"{self._spec.digest()[:16]}-split{self._split_seed}"
        return checkpoint_path(self._checkpoint, self.name, run_key, seed)

    def _flush(
        self, sink: MetricSink, seed: int, steps: NDArray[np.int64], rows: NDArray[np.float32]
    ) -> None:
        per_flush = self._spec.flush_every_steps // self._spec.metrics_every_steps
        for lo in range(0, len(steps), per_flush):
            hi = lo + per_flush
            sink.write(MetricWindow((seed,), steps[lo:hi], rows[None, lo:hi]))

    def _load(self, state: TrainState) -> tuple[HookedTransformer, torch.optim.AdamW]:
        """The oracle with ``state``'s parameters and AdamW moments, ready to step."""
        device = self._lane.device.value
        model = make_oracle(self._spec.model, 0, device)
        named = dict(model.named_parameters())
        with torch.no_grad():
            for k, p in named.items():
                p.copy_(state.params[k])
        optimizer = make_oracle_optimizer(model, self._spec.optim)
        for k, p in named.items():
            optimizer.state[p] = {
                "step": torch.tensor(float(state.step), dtype=torch.float32),
                "exp_avg": state.adam_m[k].to(device).clone(),
                "exp_avg_sq": state.adam_v[k].to(device).clone(),
            }
        return model, optimizer
