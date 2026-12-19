"""Verbatim excerpt of the reference trainer's ``src/grokking/train.py``: the oracle optimizer factory.

Never edit below the first marker; ``tests/contract/test_source_excerpts.py`` pins the code lines.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from transformer_lens import HookedTransformer

    from cgeval.core.source_types import (
        LayerLRConfig,
        LayerWDConfig,
        OptimizerConfig,
        TrainingScheduleConfig,
    )

# >>> source src/grokking/train.py:58-138 @1db9f078
# ── Parameter group classification ────────────────────────────────────────────

_LAYER_GROUPS = ("embed", "pos_embed", "attn", "mlp", "unembed", "bias", "norm", "other")


def _classify_param(name: str) -> str:
    """Map a TransformerLens parameter name to its layer-group classification.

    Args:
        name: Parameter name from model.named_parameters().

    Returns:
        Group name: "embed", "pos_embed", "attn", "mlp", "unembed", "bias", "norm", or "other".
    """
    if ".b_" in name:
        return "bias"
    if ".ln" in name or name.startswith("ln_"):
        return "norm"
    if name.startswith("embed."):
        return "embed"
    if "pos_embed" in name:
        return "pos_embed"
    if name.startswith("unembed."):
        return "unembed"
    if ".attn." in name:
        return "attn"
    if ".mlp." in name:
        return "mlp"
    return "other"


def make_optimizer(
    model: HookedTransformer,
    cfg: OptimizerConfig,
    schedule: TrainingScheduleConfig | None = None,
) -> torch.optim.AdamW:
    """Create AdamW optimizer, optionally with per-layer parameter groups.

    Per-layer groups are only created when ``schedule.use_per_layer_groups=True``.
    Each group stores ``_lr_scale`` and ``_wd_scale`` so that
    ``update_optimizer_hyperparams`` can recompute absolute LR/WD on every step
    without touching the scale ratios.
    """
    if schedule is None or not schedule.use_per_layer_groups:
        return torch.optim.AdamW(
            model.parameters(),
            lr=cfg.lr,
            betas=(cfg.beta1, cfg.beta2),
            eps=cfg.eps,
            weight_decay=cfg.weight_decay,
        )

    group_params: dict[str, list[torch.nn.Parameter]] = {g: [] for g in _LAYER_GROUPS}
    for pname, param in model.named_parameters():
        group_params[_classify_param(pname)].append(param)

    layer_lr: LayerLRConfig = schedule.layer_lr
    layer_wd: LayerWDConfig = schedule.layer_wd

    param_groups = []
    for group_name in _LAYER_GROUPS:
        params = group_params[group_name]
        if not params:
            continue
        lr_scale = getattr(layer_lr, group_name, 1.0)
        wd_scale = getattr(layer_wd, group_name, 1.0)
        param_groups.append(
            {
                "params": params,
                "lr": cfg.lr * lr_scale,
                "weight_decay": cfg.weight_decay * wd_scale,
                "_lr_scale": lr_scale,
                "_wd_scale": wd_scale,
            }
        )

    return torch.optim.AdamW(
        param_groups,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
    )
# <<< source
