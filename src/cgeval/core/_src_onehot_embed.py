"""Verbatim excerpt of the reference trainer's ``src/grokking/runtimes/cudagraph/onehot_embed.py``.

The exact-gather embedding with a one-hot GEMM backward. Never edit below the first marker;
``tests/contract/test_source_excerpts.py`` pins the code lines.
"""

from __future__ import annotations

from typing import cast

import torch
from transformer_lens.components.embed import Embed

# >>> source src/grokking/runtimes/cudagraph/onehot_embed.py:20-118 @1db9f078
def _onehot(x: torch.Tensor, vocab: int, dtype: torch.dtype) -> torch.Tensor:
    # Comparison with an arange, not F.one_hot, whose value check forces a host sync and cannot be
    # graph-captured.
    return (x.unsqueeze(-1) == torch.arange(vocab, device=x.device)).to(dtype)


# The backward GEMM has a tiny output (V x d, or V x seeds*d under cg_vec's vmap) and a long
# reduction (every token). cuBLAS picks a no-split-K fp32 sgemm for it: ~8 CTAs on 128 SMs, 0.87 ms
# of a ~6 ms cg_vec step, a 6-8% perf-gate regression (115b). Splitting the reduction by hand into
# a bmm + fixed-order sum restores it (k=10: 1.35 -> 0.69 ms on the 4090, 4e-7 rel vs the gather).
# Single-seed cg has the same rows but 1/seeds the output width; there the split costs
# ~3.6% steps/s (354.0 vs 367.4, 3 interleaved pairs, 4090,
# data_analysis/validation/onehot/splitk_bench), so OneHotEmbed runs unsplit.
_MAX_SPLIT_K = 12


def _split_k(n_rows: int) -> int:
    """Largest divisor of n_rows <= _MAX_SPLIT_K (1 if none): reshape-only chunks, no padding copy."""
    return next(k for k in range(min(_MAX_SPLIT_K, n_rows), 0, -1) if n_rows % k == 0)


def _onehot_t_matmul(onehot: torch.Tensor, grad: torch.Tensor, split: bool) -> torch.Tensor:
    """``onehot.T @ grad`` for onehot [N, V], grad [N, d]; ``split`` -> split-K bmm, fixed-order sum."""
    n_rows = onehot.shape[0]
    k = _split_k(n_rows) if split else 1
    chunks = onehot.view(k, n_rows // k, -1).transpose(1, 2) @ grad.view(k, n_rows // k, -1)
    return chunks.sum(0)


# A dense [N, V] fp32 one-hot is ~3.7 GB at p=1009 (916K rows x 1009) and pushed the 1-seed bedrock
# smoke past the 20 GiB cap. Above this budget the one-hot is built one row chunk at a
# time, each chunk's GEMM a split-K partial, summed in fixed order. Below it (p=113: ~5 MB) the
# path is unchanged, so production numerics and speed are untouched.
_ONEHOT_BUDGET_BYTES = 256 * 2**20


def _chunked_onehot_t_matmul(x: torch.Tensor, grad: torch.Tensor, vocab: int) -> torch.Tensor:
    """``one_hot(x).T @ grad`` for x [N], grad [N, d], building one-hot per row chunk."""
    chunk_rows = max(1, _ONEHOT_BUDGET_BYTES // (vocab * grad.element_size()))
    partials = [
        _onehot(x[i : i + chunk_rows], vocab, grad.dtype).T @ grad[i : i + chunk_rows]
        for i in range(0, x.shape[0], chunk_rows)
    ]
    return torch.stack(partials).sum(0)


class _GatherGemmBackward(torch.autograd.Function):
    """Forward ``w_e[x]`` (exact); backward ``one_hot(x)^T @ grad`` as one fp32 GEMM."""

    # setup_context form + generated vmap rule: cg_vec vmaps fwd_multilayer_rms over seeds, and
    # the legacy ctx-in-forward form raises under functorch transforms.
    generate_vmap_rule = True

    @staticmethod
    def forward(w_e: torch.Tensor, x: torch.Tensor, split: bool) -> torch.Tensor:
        return w_e[x]

    @staticmethod
    def setup_context(
        ctx: torch.autograd.function.FunctionCtx,
        inputs: tuple[torch.Tensor, torch.Tensor, bool],
        output: torch.Tensor,
    ) -> None:
        w_e, x, split = inputs
        ctx.save_for_backward(x)
        ctx.vocab = w_e.shape[0]
        ctx.split = split

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor, None, None]:
        (grad,) = grad_outputs
        x = cast(torch.Tensor, ctx.saved_tensors[0])
        vocab = cast(int, ctx.vocab)
        x_flat = x.flatten()
        grad_flat = grad.flatten(0, -2)
        is_chunked = x_flat.numel() * vocab * grad.element_size() > _ONEHOT_BUDGET_BYTES
        # True fp32 even when the run uses TF32 ("high"): TF32 would round grad to a 10-bit
        # mantissa, which the gather's index_add never does. Host-side flag, read at kernel
        # dispatch, so it holds inside CUDA-graph capture too. ~0.3 GFLOP at 1L mod-113 size.
        prev = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            if is_chunked:
                return _chunked_onehot_t_matmul(x_flat, grad_flat, vocab), None, None
            onehot = _onehot(x_flat, vocab, grad.dtype)
            return _onehot_t_matmul(onehot, grad_flat, ctx.split), None, None
        finally:
            torch.set_float32_matmul_precision(prev)


def embed_tokens(w_e: torch.Tensor, x: torch.Tensor, split: bool = True) -> torch.Tensor:
    """``w_e[x]`` with a GEMM backward. w_e [V, d_model], x [B, pos] -> [B, pos, d_model].

    ``split`` = split-K backward; pays off only under cg_vec's seed vmap.
    """
    out: torch.Tensor = _GatherGemmBackward.apply(w_e, x, split)
    return out
# <<< source

# >>> source src/grokking/runtimes/cudagraph/onehot_embed.py:121-141 @1db9f078
class OneHotEmbed(Embed):
    """``Embed`` whose forward is the one-hot GEMM; parameters and state_dict keys unchanged."""

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return embed_tokens(self.W_E, tokens, split=False)  # single-seed: unsplit is faster


def use_onehot_embed(model: torch.nn.Module) -> None:
    """Swap ``model.embed`` for a ``OneHotEmbed`` that reuses the same ``W_E`` Parameter.

    Reusing the Parameter keeps init, RNG draws and parameter identity, so call this before the
    optimizer is built and nothing downstream sees a difference but the kernel.
    """
    embed = model.embed
    if not isinstance(embed, Embed):
        raise TypeError(f"model.embed is {type(embed).__name__}, expected transformer_lens Embed")
    if embed.cfg.post_embedding_ln:
        raise ValueError("post_embedding_ln is not supported by the one-hot embed swap")
    swapped = OneHotEmbed(embed.cfg)
    swapped.W_E = embed.W_E
    model.embed = swapped
# <<< source
