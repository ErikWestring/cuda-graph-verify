"""The source's config classes, reduced to the fields the pasted capture and trainer code reads.

``_src_capture`` and ``_src_trainer`` annotate and read ``ExperimentConfig`` exactly as the
reference trainer does (``cfg.model.d_mlp``, ``cfg.schedule.wd_spike.enabled``,
``model_copy(update=...)``), so these are pydantic models with the same names and attribute paths.
``from_run_spec`` fills them from a ``RunSpec``; every value the spec does not carry is the source
default for the cudagraph lanes.
"""

import dataclasses
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict

from cgeval.core.phase_fsm import Transitions
from cgeval.core.spec import RunSpec

__all__ = [
    "ExperimentConfig",
    "LoggingConfig",
    "ModelConfig",
    "OptimizerConfig",
    "TaskConfig",
    "TrainingConfig",
    "TrainingScheduleConfig",
    "TransitionConfig",
]


class _Frozen(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)


class ModelConfig(_Frozen):
    """Model dimensions; hooks off, as the cudagraph lanes force."""

    n_layers: int
    d_model: int
    n_heads: int
    d_head: int
    d_mlp: int
    act_fn: Literal["relu"] = "relu"
    normalization_type: Literal["none"] = "none"
    attn_only: bool = False
    use_attn_result: bool = False
    use_hook_mlp_in: bool = False


class TaskConfig(_Frozen):
    """The mod-p addition task and its split."""

    modulus: int
    train_fraction: float
    data_seed: int
    operation: Literal["add"] = "add"
    random_labels: bool = False

    @property
    def group_size(self) -> int:
        """Label range."""
        return self.modulus

    @property
    def d_vocab(self) -> int:
        """Residues plus the '=' token."""
        return self.modulus + 1

    @property
    def d_vocab_out(self) -> int:
        """One logit per residue."""
        return self.modulus

    @property
    def n_ctx(self) -> int:
        """Tokens ``[a, b, =]``."""
        return 3

    @property
    def n_total(self) -> int:
        """Every ``(a, b)`` pair."""
        return self.modulus**2

    @property
    def n_train(self) -> int:
        """The source's train size: the floor of ``n_total * train_fraction``."""
        return int(self.n_total * self.train_fraction)


class TrainingConfig(_Frozen):
    """Run length, precision and determinism."""

    total_steps: int
    matmul_precision: str
    deterministic: bool = True
    batch_size: str = "full"
    dtype: str = "float32"
    compile: bool = False
    compile_mode: str = "default"
    early_stop_post_grok_steps: int = 0
    early_stop_min_steps: int = 0


class OptimizerConfig(_Frozen):
    """AdamW values; no clipping, plain AdamW."""

    lr: float
    beta1: float
    beta2: float
    eps: float
    weight_decay: float
    variant: str = "adamw"
    gradient_clip: float | None = None


class TransitionConfig(_Frozen):
    """Phase thresholds: the fields of ``phase_fsm.Transitions``."""

    memorizing_train_acc: float
    memorized_sustain_steps: int
    memorized_train_loss: float
    memorized_grad_cos_sustain: int
    grokking_onset_test_acc: float
    grokked_test_acc: float
    grokked_sustain_steps: int


class WdSpikeConfig(_Frozen):
    """The weight-decay spike; off, so the graph runs the arithmetic eager runs."""

    enabled: bool = False
    mode: str = "phase"
    start_phase: str = "MEMORIZED"
    end_phase: str = "GROKKED"
    multiplier: float = 1.0
    end_phase_extra_steps: int = 500


def _wd_spike(multiplier: float) -> WdSpikeConfig:
    """The spike block for ``multiplier``: off at 1.0, else on from MEMORIZED to GROKKED + 500."""
    if multiplier == 1.0:
        return WdSpikeConfig()
    return WdSpikeConfig(enabled=True, multiplier=multiplier)


class LossConfig(_Frozen):
    """Plain cross-entropy."""

    label_smoothing: float = 0.0


class TrainingScheduleConfig(_Frozen):
    """The schedule fields the cudagraph validator checks against their defaults."""

    wd_spike: WdSpikeConfig = WdSpikeConfig()
    loss: LossConfig = LossConfig()


class LoggingConfig(_Frozen):
    """Metric cadence. FFT frames are not carried, so their cadences only need to be aligned."""

    metrics_every: int
    sparse_fft_every: int
    fft_every_long: int
    ckpt_every: int
    ckpt_every_long: int
    long_run_step: int = 1_000_000
    dense_mem_window: int = 0


class InterventionConfig(_Frozen):
    """No interventions."""

    enabled: bool = False


class ExperimentConfig(_Frozen):
    """The root the pasted code reads."""

    experiment_id: str = "cgeval"
    model: ModelConfig
    task: TaskConfig
    training: TrainingConfig
    optimizer: OptimizerConfig
    transitions: TransitionConfig
    schedule: TrainingScheduleConfig
    logging: LoggingConfig
    intervention: InterventionConfig = InterventionConfig()

    @classmethod
    def from_run_spec(
        cls, spec: RunSpec, split_seed: int, matmul_precision: str
    ) -> "ExperimentConfig":
        """The config a cudagraph lane runs for ``spec``."""
        m, o, t = spec.model, spec.optim, Transitions()
        return cls(
            model=ModelConfig(
                n_layers=int(m.depth),
                d_model=m.d_model,
                n_heads=m.n_heads,
                d_head=m.d_head,
                d_mlp=m.d_mlp,
            ),
            task=TaskConfig(modulus=m.p, train_fraction=spec.train_fraction, data_seed=split_seed),
            training=TrainingConfig(total_steps=spec.n_steps, matmul_precision=matmul_precision),
            optimizer=OptimizerConfig(
                lr=o.lr, beta1=o.beta1, beta2=o.beta2, eps=o.eps, weight_decay=o.weight_decay
            ),
            transitions=TransitionConfig.model_validate(dataclasses.asdict(t)),
            schedule=TrainingScheduleConfig(wd_spike=_wd_spike(o.wd_spike_multiplier)),
            logging=LoggingConfig(
                metrics_every=spec.metrics_every_steps,
                sparse_fft_every=spec.metrics_every_steps,
                fft_every_long=spec.metrics_every_steps,
                ckpt_every=spec.flush_every_steps,
                ckpt_every_long=spec.flush_every_steps,
            ),
        )

    def to_json(self) -> str:
        """The config as JSON, as the source's checkpoint payload stores it."""
        return self.model_dump_json()
