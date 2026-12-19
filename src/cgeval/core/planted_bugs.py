"""Planted-bug canaries: known faults a backend can be told to contain, and where each must show.

A canary shows the tests bite, at a fixed cost: the fault is planted, not found by search.
A ``FaultPlan`` names the faults a trainer would contain; no trainer and not the registry
accepts one yet, so the canary runner (``app/canary.py``) plants its faults without a plan.
"""

from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

from cgeval.core.verdicts import Stage

__all__ = ["ArithmeticFault", "FaultPlan", "PlantedBug", "RuntimeFault", "VecFault"]


class ArithmeticFault(Enum):
    """A fault in the maths of the step."""

    NOISE_ON_CPU_RERUN = "noise_on_cpu_rerun"
    NO_WEIGHT_DECAY = "no_weight_decay"
    WRONG_BETA2 = "wrong_beta2"
    ONE_SEED_WD_MULTIPLIER = "one_seed_wd_multiplier"
    STALE_STEP_COUNTER = "stale_step_counter"
    BIAS_CORRECTION_OFF_BY_ONE = "bias_correction_off_by_one"
    MISSING_INV_SQRT_D_HEAD = "missing_inv_sqrt_d_head"
    MASK_OFF_BY_ONE = "mask_off_by_one"
    HEAD_TRANSPOSED_W_O = "head_transposed_w_o"
    ADAMW_EPS_1E7 = "adamw_eps_1e7"
    WD_OFF_AFTER_5K = "wd_off_after_5k"
    ATTN_SCALE_USES_D_MODEL = "attn_scale_uses_d_model"


class RuntimeFault(Enum):
    """A fault in how the step is captured, replayed or offloaded."""

    SINGLE_ASYNC_BUFFER = "single_async_buffer"
    CAPTURE_TIME_CONSTANT_LR = "capture_time_constant_lr"
    STALE_INPUT_POINTER = "stale_input_pointer"
    ITEM_IN_WINDOW = "item_in_window"


class VecFault(Enum):
    """A fault planted into the canary copy of the vectorized trainer; one member per fault.

    The ``*_CONTROL`` members are not faults: they are the correct counterpart a check compares
    against (a scheduled lr the graph reads, a batch loaded into the captured buffer, a graph-safe
    random draw). ``None`` in place of a member is the trainer with nothing planted.
    """

    GRADS_NOT_RESET = "vec_grads_not_reset"
    CROSS_SEED_LEAK = "vec_cross_seed_leak"
    FROZEN_LR = "vec_frozen_lr"
    STALE_INPUT_POINTER = "vec_stale_input_pointer"
    HOST_SYNC_IN_WINDOW = "vec_host_sync_in_window"
    RNG_BAKED = "vec_rng_baked"
    TF32_ON = "vec_tf32_on"
    TF32_MATMUL_AND_CUDNN = "vec_tf32_matmul_and_cudnn"
    BF16_AUTOCAST = "vec_bf16_autocast"
    FP16_AUTOCAST = "vec_fp16_autocast"
    FASTMATH_MATMUL = "vec_fastmath_matmul"
    NEAR_THRESHOLD_MATH = "vec_near_threshold_math"
    BIT_FLIP = "vec_bit_flip"
    LABEL_MISALIGNED = "vec_label_misaligned"
    SCHEDULED_LR_CONTROL = "vec_scheduled_lr_control"
    LOAD_IN_PLACE_CONTROL = "vec_load_in_place_control"
    GRAPH_SAFE_RNG_CONTROL = "vec_graph_safe_rng_control"


@dataclass(frozen=True)
class FaultPlan:
    """The faults one backend contains; ``NONE`` is the only plan a real run uses."""

    arithmetic: ArithmeticFault | None = None
    runtime: RuntimeFault | None = None

    NONE: ClassVar["FaultPlan"]


FaultPlan.NONE = FaultPlan()


class PlantedBug(Enum):
    """One member per canary of the kill matrix (the contract canaries live in contract tests)."""

    NOISE_ON_CPU_RERUN = "noise_on_cpu_rerun"
    NO_WEIGHT_DECAY = "no_weight_decay"
    WRONG_BETA2 = "wrong_beta2"
    ONE_SEED_WD_MULTIPLIER = "one_seed_wd_multiplier"
    STALE_STEP_COUNTER = "stale_step_counter"
    BIAS_CORRECTION_OFF_BY_ONE = "bias_correction_off_by_one"
    MISSING_INV_SQRT_D_HEAD = "missing_inv_sqrt_d_head"
    MASK_OFF_BY_ONE = "mask_off_by_one"
    HEAD_TRANSPOSED_W_O = "head_transposed_w_o"
    SINGLE_ASYNC_BUFFER = "single_async_buffer"
    CAPTURE_TIME_CONSTANT_LR = "capture_time_constant_lr"
    STALE_INPUT_POINTER = "stale_input_pointer"
    ITEM_IN_WINDOW = "item_in_window"
    ADAMW_EPS_1E7 = "adamw_eps_1e7"
    WD_OFF_AFTER_5K = "wd_off_after_5k"
    ATTN_SCALE_USES_D_MODEL = "attn_scale_uses_d_model"
    LR_OFF_BY_10PCT = "lr_off_by_10pct"
    VEC_GRADS_NOT_RESET = "vec_grads_not_reset"
    VEC_CROSS_SEED_LEAK = "vec_cross_seed_leak"
    VEC_FROZEN_LR = "vec_frozen_lr"
    VEC_STALE_INPUT_POINTER = "vec_stale_input_pointer"
    VEC_HOST_SYNC_IN_WINDOW = "vec_host_sync_in_window"
    VEC_RNG_BAKED = "vec_rng_baked"
    VEC_TF32_ON = "vec_tf32_on"
    VEC_TF32_MATMUL_AND_CUDNN = "vec_tf32_matmul_and_cudnn"
    VEC_BF16_AUTOCAST = "vec_bf16_autocast"
    VEC_FP16_AUTOCAST = "vec_fp16_autocast"
    VEC_FASTMATH_MATMUL = "vec_fastmath_matmul"
    VEC_NEAR_THRESHOLD_MATH = "vec_near_threshold_math"
    VEC_BIT_FLIP = "vec_bit_flip"
    VEC_LABEL_MISALIGNED = "vec_label_misaligned"

    @property
    def fault_plan(self) -> FaultPlan:
        """The plan to hand a backend; drift-data canaries alter series, not a backend."""
        if self.value in {f.value for f in ArithmeticFault}:
            return FaultPlan(arithmetic=ArithmeticFault(self.value))
        if self.value in {f.value for f in RuntimeFault}:
            return FaultPlan(runtime=RuntimeFault(self.value))
        return FaultPlan.NONE

    @property
    def vec_fault(self) -> VecFault | None:
        """The canary-trainer fault this bug plants, or None for a bug of another trainer."""
        return VecFault(self.value) if self.value in {f.value for f in VecFault} else None

    @property
    def expected_first_red(self) -> Stage:
        """The stage that must be the first red."""
        return _EXPECTED_FIRST_RED[self]


_S = Stage
_EXPECTED_FIRST_RED: dict[PlantedBug, Stage] = {
    PlantedBug.NOISE_ON_CPU_RERUN: _S.S1_AA_CALIBRATE,
    PlantedBug.NO_WEIGHT_DECAY: _S.S2_PER_OP,
    PlantedBug.WRONG_BETA2: _S.S2_PER_OP,
    PlantedBug.ONE_SEED_WD_MULTIPLIER: _S.S2_PER_OP,
    PlantedBug.STALE_STEP_COUNTER: _S.S2_PER_OP,
    PlantedBug.BIAS_CORRECTION_OFF_BY_ONE: _S.S2_PER_OP,
    PlantedBug.MISSING_INV_SQRT_D_HEAD: _S.S2_PER_OP,
    PlantedBug.MASK_OFF_BY_ONE: _S.S2_PER_OP,
    PlantedBug.HEAD_TRANSPOSED_W_O: _S.S2_PER_OP,
    PlantedBug.SINGLE_ASYNC_BUFFER: _S.S3_BIT_EXACT,
    PlantedBug.CAPTURE_TIME_CONSTANT_LR: _S.S3_BIT_EXACT,
    PlantedBug.STALE_INPUT_POINTER: _S.S3_BIT_EXACT,
    PlantedBug.ITEM_IN_WINDOW: _S.S3_BIT_EXACT,
    PlantedBug.ADAMW_EPS_1E7: _S.S2_PER_OP,
    PlantedBug.WD_OFF_AFTER_5K: _S.S2_PER_OP,
    PlantedBug.ATTN_SCALE_USES_D_MODEL: _S.S2_PER_OP,
    PlantedBug.LR_OFF_BY_10PCT: _S.S4_ONE_STEP_FP64,
    PlantedBug.VEC_GRADS_NOT_RESET: _S.S3_BIT_EXACT,
    PlantedBug.VEC_CROSS_SEED_LEAK: _S.S3_BIT_EXACT,
    PlantedBug.VEC_FROZEN_LR: _S.S3_BIT_EXACT,
    PlantedBug.VEC_STALE_INPUT_POINTER: _S.S3_BIT_EXACT,
    PlantedBug.VEC_HOST_SYNC_IN_WINDOW: _S.S3_BIT_EXACT,
    PlantedBug.VEC_RNG_BAKED: _S.S3_BIT_EXACT,
    PlantedBug.VEC_TF32_ON: _S.S3_BIT_EXACT,
    PlantedBug.VEC_TF32_MATMUL_AND_CUDNN: _S.S3_BIT_EXACT,
    PlantedBug.VEC_BF16_AUTOCAST: _S.S3_BIT_EXACT,
    PlantedBug.VEC_FP16_AUTOCAST: _S.S3_BIT_EXACT,
    PlantedBug.VEC_FASTMATH_MATMUL: _S.S3_BIT_EXACT,
    PlantedBug.VEC_NEAR_THRESHOLD_MATH: _S.S3_BIT_EXACT,
    PlantedBug.VEC_BIT_FLIP: _S.S3_BIT_EXACT,
    PlantedBug.VEC_LABEL_MISALIGNED: _S.S3_BIT_EXACT,
}
