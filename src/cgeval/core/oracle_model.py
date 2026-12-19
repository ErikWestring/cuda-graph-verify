"""The reference arithmetic: the source's TransformerLens model and ``torch.optim.AdamW``.

``make_model`` and ``make_optimizer`` are ``_src_model`` / ``_src_train_optim``, code-identical to
the reference trainer. The views below carry the source config attribute names those functions read.
The oracle shares no forward code with ``fastmath`` (TransformerLens einsums against the hand-rolled
last-position forward), so agreement between the two is evidence, not tautology.
"""

import contextlib
import io
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor
from transformer_lens import HookedTransformer

from cgeval.core._src_model import make_model
from cgeval.core._src_train_optim import make_optimizer
from cgeval.core.spec import ModelSpec, OptimSpec

__all__ = ["make_oracle", "make_oracle_optimizer", "oracle_last_logits"]


@dataclass(frozen=True)
class _ModelView:
    """The ``ModelConfig`` fields ``make_model`` reads; hooks off, as the cudagraph lanes force."""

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


@dataclass(frozen=True)
class _TaskView:
    """The ``TaskConfig`` fields ``make_model`` reads: p residues plus the '=' token in, p out."""

    d_vocab: int
    d_vocab_out: int
    n_ctx: int


def make_oracle(spec: ModelSpec, seed: int, device: str = "cpu") -> HookedTransformer:
    """Build the source's model for ``spec`` from ``seed``, uncompiled, in float32."""
    model_view = _ModelView(int(spec.depth), spec.d_model, spec.n_heads, spec.d_head, spec.d_mlp)
    task_view = _TaskView(d_vocab=spec.p + 1, d_vocab_out=spec.p, n_ctx=spec.n_ctx)
    with contextlib.redirect_stdout(io.StringIO()):  # the model library prints device chatter
        model: HookedTransformer = make_model(model_view, task_view, seed, device, compile=False)
    return model


def oracle_last_logits(model: HookedTransformer, tokens: Tensor) -> Tensor:
    """Return the logits ``(batch, p)`` at the last position of ``tokens`` ``(batch, n_ctx)``."""
    logits: Tensor = model(tokens)
    return logits[:, -1, :]


def make_oracle_optimizer(model: HookedTransformer, optim: OptimSpec) -> torch.optim.AdamW:
    """Return the source's AdamW for ``model`` with the spec's values (no per-layer groups)."""
    optimizer: torch.optim.AdamW = make_optimizer(model, optim)
    return optimizer
