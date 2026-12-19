"""Verbatim excerpt of the reference trainer's ``src/grokking/train.py``: the eager oracle training loop.

Determinism setup, ``train_step`` and ``evaluate``. Never edit below the first marker;
``tests/contract/test_source_excerpts.py`` pins the code lines.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from cgeval.core.errors import TrainingContractError

if TYPE_CHECKING:
    from transformer_lens import HookedTransformer

    from cgeval.core.source_types import TrainingConfig


# >>> source src/grokking/train.py:25-56 @1db9f078
# ### CHANGE_PROHIBITED: pytorch eager training loop (oracle and reference implementation) ###
@dataclass
class StepOutputs:
    """Outputs from a single training step."""

    loss: float
    acc: float
    grad_norm: float


def setup_determinism(seed: int, cfg: TrainingConfig) -> None:
    """Configure all RNG streams for reproducible training.

    Args:
        seed: Random seed for all RNG streams (torch, numpy, python).
        cfg: Training configuration specifying determinism level and precision.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    # Default "high" = TF32 on Ampere+ (~10% throughput); parity runs set "highest".
    torch.set_float32_matmul_precision(cfg.matmul_precision)
    if cfg.deterministic:
        # warn_only=False: if any op lacks a deterministic implementation,
        # raise immediately rather than silently falling back. A "deterministic"
        # run that actually isn't is worse than knowing it upfront.
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# <<< source

# >>> source src/grokking/train.py:141-322 @1db9f078
def get_batch(
    inputs: torch.Tensor,  # already on target device
    labels: torch.Tensor,  # already on target device
    batch_size: str | int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a batch of examples, either full or randomly sampled.

    Args:
        inputs: Input tensor already on target device.
        labels: Label tensor already on target device.
        batch_size: Number of samples ("full" for entire dataset, or integer count).

    Returns:
        Tuple of (batch_inputs, batch_labels).
    """
    if batch_size == "full":
        return inputs, labels
    idx = torch.randperm(inputs.shape[0], device=inputs.device)[: int(batch_size)]
    return inputs[idx], labels[idx]


def _perp_project_grads_eager(model: HookedTransformer, perp_alpha: float, perp_mode: str) -> None:
    """Oppose the θ-parallel (NLM) gradient component for all model parameters.

    Mirrors cg_vec_adj._perp_project_grads() for the single-seed eager path.
    perp_mode: "full" (⊥AdamW, α·c·θ removed), "sign" (remove c·θ only when c < 0, i.e. when the
    descent step would grow ‖θ‖), "push" not supported here.
    """
    params_with_grad = [(p, p.grad) for p in model.parameters() if p.grad is not None]
    if not params_with_grad:
        return
    dot_gp = sum((g.reshape(-1) * p.reshape(-1)).sum() for p, g in params_with_grad)
    norm_sq = sum(p.reshape(-1).pow(2).sum() for p, _ in params_with_grad)
    if perp_mode == "full":
        c = float(dot_gp / (norm_sq + 1e-12))
        scale = perp_alpha * c
        for p, g in params_with_grad:
            g.sub_(scale * p)
    elif perp_mode == "sign":
        c_neg = min(0.0, float(dot_gp / (norm_sq + 1e-12)))
        for p, g in params_with_grad:
            g.sub_(c_neg * p)


def _apply_signsgd_grads_eager(model: HookedTransformer) -> None:
    """Replace all model gradients with their signs (element-wise).

    Args:
        model: Model whose gradients to binarize.
    """
    """Replace each gradient with its sign (elementwise) — single-seed eager path."""
    for p in model.parameters():
        if p.grad is not None:
            p.grad.copy_(p.grad.sign())


def _stablemax_ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """StableMax cross-entropy — the eager reference for the stablemax objective.

    Math-identical to the cudagraph path (runtimes/cudagraph/vec_adj.py:_stablemax_ce_loss)
    so the eager pytorch run is a faithful oracle for the cg_vec_adj stablemax cells.

    Args:
        logits: Model output logits [batch, num_classes].
        labels: Ground truth class labels [batch].

    Returns:
        Scalar loss tensor.
    """
    s_pos = logits + 1.0
    # Clamp before division: without this, autograd evaluates 1/(1-logits) for ALL elements,
    # producing inf when logits>=1.0, and inf*0=NaN in the backward pass even for masked entries.
    s_neg = 1.0 / (1.0 - logits.clamp(max=1.0 - 1e-7))
    s = torch.where(logits >= 0.0, s_pos, s_neg)
    p = s / s.sum(dim=-1, keepdim=True)
    chosen = p[torch.arange(logits.shape[0], device=logits.device), labels]
    return -torch.log(chosen + 1e-12).mean()


def train_step(
    model: HookedTransformer,
    optimizer: torch.optim.AdamW,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    grad_clip: float | None,
    label_smoothing: float = 0.0,
    l1_lambda: float = 0.0,
    optimizer_variant: str = "adamw",
    perp_alpha: float = 1.0,
    loss_type: str = "cross_entropy",
) -> StepOutputs:
    """Execute one forward-backward training step with optional gradient modifications.

    Args:
        model: Model to train.
        optimizer: AdamW optimizer.
        inputs: Batch inputs [batch, ...].
        labels: Batch labels [batch].
        grad_clip: Gradient norm clipping threshold (None to disable).
        label_smoothing: Label smoothing parameter for cross-entropy (0.0 disables).
        l1_lambda: L1 regularization weight (0.0 disables).
        optimizer_variant: "adamw", "perp_adamw", "perp_adamw_sign", or "signsgd".
        perp_alpha: Scaling factor for perpendicular projection.
        loss_type: "cross_entropy" or "stablemax_ce".

    Returns:
        StepOutputs with loss, accuracy, and gradient norm.

    Raises:
        TrainingContractError: If loss becomes non-finite.
    """
    logits = model(inputs)[:, -1, :]  # [n, d_vocab_out]
    if loss_type == "stablemax_ce":
        loss = _stablemax_ce_loss(logits, labels)
    else:
        loss = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)

    if l1_lambda > 0.0:
        # L1 over weight matrices only (dim >= 2). Biases and LayerNorm gains/biases
        # are excluded, mirroring the weight-decay grouping — shrinking 1-D params
        # toward zero gives little regularisation benefit and can destabilise LN. (M3)
        l1 = sum(p.abs().sum() for p in model.parameters() if p.dim() >= 2)
        loss = loss + l1_lambda * l1

    optimizer.zero_grad()
    loss.backward()

    if not torch.isfinite(loss):
        raise TrainingContractError(f"NaN/Inf loss at training step: loss={loss.item()}")

    # Fail closed: the eager path is the parity oracle, so an accepted-but-
    # unimplemented variant (e.g. perp_adamw_push, implemented only by the adj
    # runtime) must raise rather than silently run plain AdamW. (gate-drift bug class)
    _EAGER_VARIANTS = frozenset({"adamw", "perp_adamw", "perp_adamw_sign", "signsgd"})
    if optimizer_variant not in _EAGER_VARIANTS:
        raise NotImplementedError(
            f"eager train_step does not implement optimizer_variant={optimizer_variant!r} "
            f"(implemented: {sorted(_EAGER_VARIANTS)}); use the cg_vec_adj runtime"
        )
    _PERP_MODES = {"perp_adamw": "full", "perp_adamw_sign": "sign"}
    if optimizer_variant in _PERP_MODES:
        _perp_project_grads_eager(model, perp_alpha, _PERP_MODES[optimizer_variant])
    elif optimizer_variant == "signsgd":
        _apply_signsgd_grads_eager(model)

    # grad_norm is measured PRE-clip: it reports the true gradient magnitude the
    # optimiser saw, not the post-clip value. When grad_clip is set the logged norm
    # may exceed grad_clip. (M1)
    grad_norm = float(sum(p.grad.data.norm(2).item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5)

    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    optimizer.step()

    with torch.no_grad():
        acc = float((logits.argmax(-1) == labels).float().mean())

    return StepOutputs(loss=loss.item(), acc=acc, grad_norm=grad_norm)


@torch.no_grad()
def evaluate(
    model: HookedTransformer,
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[float, float]:
    """Evaluate model on a batch without gradient computation.

    Args:
        model: Model to evaluate.
        inputs: Batch inputs [batch, ...].
        labels: Batch labels [batch].

    Returns:
        Tuple of (loss, accuracy).
    """
    # test_loss is always CE regardless of training objective (stablemax, ortho, etc.)
    logits = model(inputs)[:, -1, :]
    loss = float(F.cross_entropy(logits, labels))
    acc = float((logits.argmax(-1) == labels).float().mean())
    return loss, acc
# <<< source
