"""METRICS: new names around the source's in-graph metric row, which is copied, never rewritten.

``FIELD_NAMES`` fixes the row's column order, and ``_record_weight_metrics`` /
``_record_grad_metrics`` fill the weight and gradient-geometry columns for every seed inside the
captured graph (``_src_vectorized``, code-identical to the reference trainer). The step body writes
the loss, accuracy and FSM columns 0-5, as in the source. The source's FFT columns are not carried.
"""

from enum import IntEnum

from cgeval.core._src_vectorized import (
    FIELD_NAMES,
)
from cgeval.core.fastmath import Params, VecAdamW
from cgeval.core.source_api import record_grad_metrics, record_weight_metrics

__all__ = ["FIELD_NAMES", "MetricName", "record_metrics"]


class MetricName(IntEnum):
    """Columns of the metric row, in ``FIELD_NAMES`` order; the value is the column index."""

    TRAIN_LOSS = 0
    TRAIN_ACC = 1
    TEST_LOSS = 2
    TEST_ACC = 3
    PHASE_CODE = 4
    WD_MULT = 5
    NORM_W_E = 6
    NORM_W_POS = 7
    NORM_W_Q = 8
    NORM_W_K = 9
    NORM_W_V = 10
    NORM_W_O = 11
    NORM_W_IN = 12
    NORM_W_OUT = 13
    NORM_W_U = 14
    ENTROPY_W_E = 15
    ENTROPY_W_IN = 16
    ENTROPY_W_OUT = 17
    ENTROPY_W_U = 18
    WEIGHT_ENTROPY = 19
    TOTAL_PARAM_NORM = 20
    GRAD_NORM = 21
    GRAD_NORM_W_E = 22
    GRAD_NORM_W_IN = 23
    GRAD_NORM_W_OUT = 24
    VHAT_NORM_W_E = 25
    VHAT_NORM_W_IN = 26
    VHAT_NORM_W_OUT = 27
    VHAT_NORM_TOTAL = 28
    C_EFF_W_IN = 29
    GRAD_COS_SIM_MEM = 30


def record_metrics(state: VecAdamW, grads: Params) -> None:
    """Fill the weight and gradient-geometry columns of ``state.static_row`` for every seed.

    Call after the AdamW step and ``fsm.update``, as the source's full graph does: the gradient
    at the MEMORIZED rising edge is latched into ``state.mem_grad`` here.
    """
    record_weight_metrics(state)
    record_grad_metrics(state, grads)
