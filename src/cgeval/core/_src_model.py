"""Verbatim excerpt of the reference trainer's ``src/grokking/model.py``: the oracle model factory.

Never edit below the first marker; ``tests/contract/test_source_excerpts.py`` pins the code lines.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

from cgeval.core.errors import ModelContractError

if TYPE_CHECKING:
    from cgeval.core.source_types import ModelConfig, TaskConfig

# >>> source src/grokking/model.py:11-95 @1db9f078
PARAM_COUNT_MIN = 1_000  # catches empty / misconfigured models
PARAM_COUNT_MAX = 10_000_000


def make_model(
    cfg: ModelConfig,
    task: TaskConfig,
    seed: int,
    device: str,
    compile: bool = True,
    compile_mode: str = "default",
) -> HookedTransformer:
    """Create and initialize a HookedTransformer model on the target device.

    Args:
        cfg: Model configuration specifying dimensions, layer counts, and activation.
        task: Task configuration specifying vocabulary and context size.
        seed: Random seed for weight initialization.
        device: Target device ("cpu" or "cuda:*").
        compile: Whether to compile the model with torch.compile (skipped on CPU).
        compile_mode: torch.compile mode ("default", "reduce-overhead", etc.).

    Returns:
        Initialized HookedTransformer on the target device.

    Raises:
        ModelContractError: If weights are non-finite or parameter count is out of bounds.
    """
    if cfg.normalization_type == "RMS_QK":
        raise ValueError(
            "normalization_type=RMS_QK has no TransformerLens model; only cg_vec_adj implements it "
            "(it builds params from the 'RMS' model)"
        )
    tl_cfg = HookedTransformerConfig(
        n_layers=cfg.n_layers,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_head=cfg.d_head,
        d_mlp=cfg.d_mlp,
        act_fn=cfg.act_fn,
        normalization_type=None if cfg.normalization_type == "none" else cfg.normalization_type,
        d_vocab=task.d_vocab,
        d_vocab_out=task.d_vocab_out,
        n_ctx=task.n_ctx,
        attn_only=cfg.attn_only,
        use_attn_result=cfg.use_attn_result,
        use_hook_mlp_in=cfg.use_hook_mlp_in,
        seed=seed,
        init_weights=True,
        # Build directly on the target device. Without this, transformer_lens
        # defaults to cuda when a GPU is present, so make_model(device="cpu")
        # initialises weights on the GPU — creating a ~388 MiB CUDA context —
        # and only then moves to cpu. Every CPU analysis worker would otherwise
        # needlessly pin a GPU context. Also makes cpu init reproducible
        # regardless of whether a GPU is present on the host.
        device=device,
    )
    model = HookedTransformer(tl_cfg)
    model = model.to(device).to(torch.float32)
    _verify_model_init(model)
    # Compile after verification so we inspect real weights, not the compiled wrapper.
    # Skip on CPU (compile only helps on CUDA) and when explicitly disabled.
    if compile and device != "cpu" and torch.cuda.is_available():
        model = cast(HookedTransformer, torch.compile(model, mode=compile_mode))
    return model


def _verify_model_init(model: HookedTransformer) -> None:
    """Verify that all weights are finite and parameter count is in expected range.

    Args:
        model: Model to verify.

    Raises:
        ModelContractError: If any weights are non-finite or parameter count is invalid.
    """
    for name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            raise ModelContractError(f"Non-finite values in initial parameter: {name}")

    n_params = sum(p.numel() for p in model.parameters())
    if not (PARAM_COUNT_MIN < n_params < PARAM_COUNT_MAX):
        raise ModelContractError(
            f"Unexpected parameter count {n_params}; expected ({PARAM_COUNT_MIN}, {PARAM_COUNT_MAX})"
        )
# <<< source

# >>> source src/grokking/model.py:118-125 @1db9f078
def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying HookedTransformer, stripping torch.compile wrapper.

    torch.compile (PyTorch ≥ 2.0) wraps the model in OptimizedModule, which
    prefixes all state_dict / named_parameters keys with '_orig_mod.'. Any code
    that looks up weights by name must call this first.
    """
    return getattr(model, "_orig_mod", model)
# <<< source
