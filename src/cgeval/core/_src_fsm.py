"""Verbatim excerpt of the reference trainer's ``src/grokking/runtimes/cudagraph/fsm.py``.

The graph-safe single-seed phase FSM and the phase names. Never edit below the first marker;
``tests/contract/test_source_excerpts.py`` pins the code lines.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from cgeval.core.source_vec_types import TransitionConfig

# >>> source src/grokking/runtimes/cudagraph/fsm.py:44-232 @1db9f078
_INF = float("inf")


class GraphPhaseFSM:
    """Graph-safe phase FSM with branchless GPU operations for CUDA-graph capture.

    All state is 0-dim float32 tensors on the specified device, using sticky
    latches and step-based sustain windows for phase transitions (INIT → MEMORIZING
    → MEMORIZED → GROKKING → GROKKED).

    Every tensor in this class is a permanent node in the CUDA graph's memory pool;
    addresses must not change after capture, so tensors are never re-allocated —
    only written to in-place with ``copy_`` / ``fill_`` / ``add_``.

    ``memorized_grad_cos_sustain > 0`` is refused at construction time: the
    ring-buffer that gate requires cannot be expressed as branchless static ops
    and is therefore not capturable.

    Args:
        transitions: Transition thresholds and sustain windows.
        device: CUDA device or device string.
        wd_boost: Weight-decay multiplier inside [MEMORIZED, GROKKED+extra_steps].
        extra_steps: Additional steps to sustain WD boost past GROKKED onset.
    """

    def __init__(
        self,
        transitions: TransitionConfig,
        device: str | torch.device,
        wd_boost: float = 1.0,
        extra_steps: int = 0,
    ) -> None:
        if transitions.memorized_grad_cos_sustain > 0:
            raise ValueError(
                "GraphPhaseFSM does not support memorized_grad_cos_sustain > 0 "
                "(grad-cos gating needs a ring buffer; use the pytorch runtime)."
            )
        if extra_steps < 0:
            raise ValueError(f"extra_steps must be >= 0, got {extra_steps}")

        # Thresholds folded as Python floats at construction (capture-time constants).
        self._acc_th = float(transitions.memorizing_train_acc)
        # memorized_train_loss <= 0 means "loss condition disabled" (legacy mode).
        loss_th = float(transitions.memorized_train_loss)
        self._loss_th = loss_th if loss_th > 0 else _INF
        self._mem_sustain = float(transitions.memorized_sustain_steps)
        self._onset_th = float(transitions.grokking_onset_test_acc)
        self._grok_th = float(transitions.grokked_test_acc)
        self._grok_sustain = float(transitions.grokked_sustain_steps)
        self._wd_boost = float(wd_boost)
        self._extra_steps = float(extra_steps)

        def scalar(value: float = 0.0) -> torch.Tensor:
            return torch.full((), value, dtype=torch.float32, device=device)

        self.step_ctr = scalar()  # advanced by tick() in every graph
        self.memorizing_latch = scalar()
        self.mem_hold = scalar()  # 0/1: composite condition held at last update
        self.mem_start = scalar()  # step stamp of the current hold's rising edge
        self.mem_latch = scalar()
        self.grokking_latch = scalar()
        self.grok_hold = scalar()
        self.grok_start = scalar()
        self.grok_latch = scalar()
        self.grok_stamp = scalar()  # step at which grok_latch first fired
        self.done_latch = scalar()
        self.wd_mult = scalar(1.0)
        self.phase_code = scalar()

    def reset(self) -> None:
        """Clear every latch/counter/stamp; multiplier back to 1x. Call before capture.

        Must be called after warmup and before graph capture so the captured replay
        starts from step 0 with no stale phase state; omitting it silently bakes
        post-warmup thresholds into the graph.
        """
        for t in (
            self.step_ctr,
            self.memorizing_latch,
            self.mem_hold,
            self.mem_start,
            self.mem_latch,
            self.grokking_latch,
            self.grok_hold,
            self.grok_start,
            self.grok_latch,
            self.grok_stamp,
            self.done_latch,
            self.phase_code,
        ):
            t.zero_()
        self.wd_mult.fill_(1.0)

    def tick(self) -> None:
        """Advance the step counter. Captured at the top of every graph body.

        Both the full and light graphs capture a ``tick()`` call so ``step_ctr``
        always reflects the true training step, even when ``update()`` is skipped
        on light-graph (non-metric) steps.  Sustain windows are measured against
        ``step_ctr``, not against ``update()`` call count, which is what makes the
        FSM exact at any ``metrics_every`` cadence.
        """
        self.step_ctr.add_(1.0)

    def _sustain(
        self, cond: torch.Tensor, hold: torch.Tensor, start: torch.Tensor, sustain_steps: float
    ) -> torch.Tensor:
        """Compute branchless sustained condition; fires after N consecutive steps.

        The ``start`` stamp is re-latched on every rising edge so a break in
        ``cond`` resets the window rather than accumulating across gaps.  All
        ops are in-place on static tensors so the function is safe to capture.

        Args:
            cond: Condition tensor (boolean-like, 0/1).
            hold: Previous state of the condition (mutated in-place).
            start: Step counter at the last rising edge (mutated in-place).
            sustain_steps: Number of consecutive steps required.

        Returns:
            Binary tensor: 1 when cond has held for >= sustain_steps, else 0.
        """
        rising = cond * (1.0 - hold)
        start.copy_(start * (1.0 - rising) + self.step_ctr * rising)
        hold.copy_(cond)
        return cond * ((self.step_ctr - start) >= sustain_steps).float()

    def update(self, train_acc: torch.Tensor, test_acc: torch.Tensor, train_loss: torch.Tensor) -> None:
        """Update all phase latches and WD multiplier based on current metrics.

        Evaluates phase gates in reverse order (GROKKED first) so each gate
        reads its predecessor's previous-update value. Call inside the full
        graph, after tick() and after metrics are recorded.

        The resulting ``wd_mult`` takes effect on the *next* step's weight-decay
        application (1-step lag), matching the production runner's
        apply-then-update ordering.  Do NOT call on light-graph steps; that
        would advance latches without advancing ``step_ctr``, corrupting sustain
        windows.

        Args:
            train_acc: Training accuracy (scalar 0-1).
            test_acc: Test accuracy (scalar 0-1).
            train_loss: Training loss (scalar ≥ 0).
        """
        # GROKKING -> GROKKED: test_acc sustained, gated on previous-update grokking_latch.
        prev_grok = self.grok_latch.clone()
        grok_cond = self.grokking_latch * (test_acc >= self._grok_th).float()
        fired = self._sustain(grok_cond, self.grok_hold, self.grok_start, self._grok_sustain)
        self.grok_latch.copy_(torch.maximum(self.grok_latch, fired))

        # Spike-window close: GROKKED + extra_steps via the GROKKED step stamp.
        # The threshold is ``extra_steps - 1`` because the production runner sets
        # end_step = grok_step + extra and applies the boost only while
        # step < end_step, with the FSM's wd_mult taking effect one step *after*
        # the update that computes it (the 1-step lag). Releasing the latch at
        # the update where (step - grok_step) >= extra - 1 therefore makes the
        # 1.0 multiplier *apply* exactly from end_step — verified step-for-step
        # against runner._apply_wd_spike by test_wd_window_matches_runner.
        # extra_steps == 0 falls out naturally: (step - stamp) >= -1 is true at
        # the firing update itself, releasing at GROKKED onset like the runner.
        grok_rising = self.grok_latch * (1.0 - prev_grok)
        self.grok_stamp.copy_(self.grok_stamp * (1.0 - grok_rising) + self.step_ctr * grok_rising)
        done_cond = self.grok_latch * ((self.step_ctr - self.grok_stamp) >= self._extra_steps - 1.0).float()
        self.done_latch.copy_(torch.maximum(self.done_latch, done_cond))

        # MEMORIZED -> GROKKING: immediate on test_acc, gated on previous-update mem_latch.
        self.grokking_latch.copy_(
            torch.maximum(self.grokking_latch, self.mem_latch * (test_acc >= self._onset_th).float())
        )

        # MEMORIZING -> MEMORIZED: composite condition sustained, gated on
        # previous-update memorizing_latch.
        mem_cond = self.memorizing_latch * ((train_acc >= self._acc_th) & (train_loss < self._loss_th)).float()
        fired = self._sustain(mem_cond, self.mem_hold, self.mem_start, self._mem_sustain)
        self.mem_latch.copy_(torch.maximum(self.mem_latch, fired))

        # INIT -> MEMORIZING: one-shot on train_acc.
        self.memorizing_latch.copy_(torch.maximum(self.memorizing_latch, (train_acc >= self._acc_th).float()))

        # Spike multiplier: boost inside [MEMORIZED, GROKKED + extra_steps].
        active = self.mem_latch * (1.0 - self.done_latch)
        self.wd_mult.copy_(1.0 + (self._wd_boost - 1.0) * active)

        # Phase index 0..4 = sum of monotone ordered latches.
        self.phase_code.copy_(self.memorizing_latch + self.mem_latch + self.grokking_latch + self.grok_latch)


PHASE_NAMES = ("INIT", "MEMORIZING", "MEMORIZED", "GROKKING", "GROKKED")
# <<< source
