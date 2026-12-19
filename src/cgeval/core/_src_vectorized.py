"""Verbatim excerpt of the reference trainer's ``src/grokking/runtimes/cudagraph/vectorized.py``.

The hand-rolled forward, the ``vmap(grad)`` builders, the in-place AdamW step, the per-seed phase
FSM and the in-graph metric row. Never edit below the first marker;
``tests/contract/test_source_excerpts.py`` pins the code lines.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch.func import grad, vmap

from cgeval.core._src_onehot_embed import embed_tokens

if TYPE_CHECKING:
    from cgeval.core.source_vec_types import TransitionConfig, VecState

# >>> source src/grokking/runtimes/cudagraph/vectorized.py:464-723 @1db9f078
def _bcast(vec_n: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Broadcast [N] or [N, ...] vector to match reference tensor's shape.

    Inserts trailing singleton dimensions so per-seed scalars broadcast
    correctly over ``ref``'s parameter dimensions without copying data.
    Used throughout ``_adamw_step`` and ``_record_grad_metrics`` to apply
    per-seed ``wd_mult`` / gradient coefficients to ``[N, *shape]`` params.

    Args:
        vec_n: Shape [N, ...] tensor to broadcast.
        ref: Reference tensor for target shape.

    Returns:
        Broadcast tensor matching reference shape (leading N dims).
    """
    return vec_n.view(vec_n.shape[0], *([1] * (ref.ndim - 1)))


_Params = dict[str, torch.Tensor]


_BatchedFn = Callable[..., Any]  # vmapped function over the seed dimension


def fwd_last_pos(p: _Params, x: torch.Tensor) -> torch.Tensor:
    """Last-position logits of the canonical 1-layer, no-LN, ReLU model.

    Math-equal to ``functional_call(model)(x)[:, -1, :]`` (same per-head Q/K/V/O,
    biases, sqrt(d_head) scale, softmax over keys) but restructured for the
    vmapped hot path — measured ~48% of fwd+bwd time was TransformerLens's
    per-head attention einsums lowering to ~61k tiny [3,32] bmms under vmap:
      - only the last position's Q/attention/MLP/unembed are computed; in a
        1-layer model earlier positions reach the loss exclusively through K/V;
      - attention score/value contractions run as mul-sum, not micro-bmms;
      - head weight matrices are pre-flattened so every matmul is one GEMM.
    The last query attends to every position, so no causal mask is needed.

    This is a 1-layer theorem: for n_layers > 1 use ``fwd_multilayer`` instead.
    Parity against TL is pinned in ``tests/test_cudagraph_vectorized.py`` (logits
    ≤ 3e-7, grads allclose) — do not change arithmetic without updating that test.

    Args:
        p: Stacked parameters dict; each value is ``[N, *shape]`` under vmap.
        x: Input tokens ``[B, seq_len]`` (B = batch within one seed, not N).

    Returns:
        Logits ``[B, d_vocab]`` at the last position.
    """
    n_batch, n_pos = x.shape
    w_q = p["blocks.0.attn.W_Q"]  # [n_heads, d_model, d_head]
    d_model, d_head = w_q.shape[-2], w_q.shape[-1]

    # one-hot GEMM backward instead of W_E[x]'s indexing_backward sort (1.13 ms/step,
    # 22-31% of kernel time). Exact gather fwd + fp32 GEMM bwd: the plain one_hot @ W_E rounded
    # W_E to TF32 under "high" (~9e-3 rel step-1 grads).
    resid = embed_tokens(p["embed.W_E"], x) + p["pos_embed.W_pos"]  # [B, pos, d_model]
    flat = resid.reshape(-1, d_model)  # [B*pos, d_model]
    w_k = p["blocks.0.attn.W_K"].permute(1, 0, 2).reshape(d_model, -1)
    w_v = p["blocks.0.attn.W_V"].permute(1, 0, 2).reshape(d_model, -1)
    k = (flat @ w_k).view(n_batch, n_pos, -1, d_head) + p["blocks.0.attn.b_K"]
    v = (flat @ w_v).view(n_batch, n_pos, -1, d_head) + p["blocks.0.attn.b_V"]

    x_last = resid[:, -1]  # [B, d_model]
    q = (x_last @ w_q.permute(1, 0, 2).reshape(d_model, -1)).view(n_batch, -1, d_head)
    q = q + p["blocks.0.attn.b_Q"]  # [B, n_heads, d_head]
    scores = (q.unsqueeze(1) * k).sum(-1) / d_head**0.5  # [B, pos, n_heads]
    z = (scores.softmax(dim=1).unsqueeze(-1) * v).sum(dim=1)  # [B, n_heads, d_head]
    w_o = p["blocks.0.attn.W_O"].reshape(-1, d_model)  # [n_heads*d_head, d_model]
    resid_mid = x_last + z.reshape(n_batch, -1) @ w_o + p["blocks.0.attn.b_O"]

    pre_act = resid_mid @ p["blocks.0.mlp.W_in"] + p["blocks.0.mlp.b_in"]
    mlp_out = torch.relu(pre_act) @ p["blocks.0.mlp.W_out"] + p["blocks.0.mlp.b_out"]
    logits: torch.Tensor = (resid_mid + mlp_out) @ p["unembed.W_U"] + p["unembed.b_U"]
    return logits


# ── Multi-layer forward (n_layers > 1) ───────────────────────────────────────────
#
# fwd_last_pos's last-position-only trick is a 1-layer THEOREM (docs/cudagraph.md
# §12.1): it holds because earlier positions reach the loss exclusively through
# the last position's attention. With >1 layer, layer L+1's attention reads K/V
# from EVERY position of layer L's output, so all layers but the last must run a
# full causal forward at all positions; only the final layer keeps the shortcut.
#
# Same hand-rolled philosophy as fwd_last_pos (mul-sum attention, flattened
# per-head GEMMs — no micro-bmms), generalised. Math-equal to the TL forward;
# pinned by tests/test_cudagraph_vectorized.py for n_layers ∈ {1,2,3}. At
# n_layers=1 fwd_multilayer reduces to _final_layer_last_pos == fwd_last_pos
# (the parity test asserts this), but the 1-layer production path stays wired to
# fwd_last_pos directly (zero regression — see _select_forward).


def _attn_all_pos(p: _Params, pre: str, resid: torch.Tensor, neg_mask: torch.Tensor) -> torch.Tensor:
    """Full causal multi-head attention at ALL positions → attn_out [B, pos, d_model].

    ``neg_mask`` is the additive causal mask [pos, pos] indexed [query i, key j]
    (0 where j ≤ i, −inf where j > i). Attention contractions run as mul-sum
    (broadcast over the tiny n_pos×n_pos×n_heads grid), avoiding per-head bmms.
    """
    n_batch, n_pos, d_model = resid.shape
    w_q = p[pre + "attn.W_Q"]  # [n_heads, d_model, d_head]
    d_head = w_q.shape[-1]
    flat = resid.reshape(-1, d_model)  # [B*pos, d_model]
    q = (flat @ w_q.permute(1, 0, 2).reshape(d_model, -1)).view(n_batch, n_pos, -1, d_head) + p[pre + "attn.b_Q"]
    k = (flat @ p[pre + "attn.W_K"].permute(1, 0, 2).reshape(d_model, -1)).view(n_batch, n_pos, -1, d_head)
    k = k + p[pre + "attn.b_K"]
    v = (flat @ p[pre + "attn.W_V"].permute(1, 0, 2).reshape(d_model, -1)).view(n_batch, n_pos, -1, d_head)
    v = v + p[pre + "attn.b_V"]
    # scores[b, i, j, h] = (q_i · k_j) / √d_head ; softmax over key j (dim=2).
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) / d_head**0.5  # [B, pos, pos, H]
    scores = scores + neg_mask.unsqueeze(-1)  # [pos, pos, 1] broadcasts over B and H
    pattern = scores.softmax(dim=2)
    z = (pattern.unsqueeze(-1) * v.unsqueeze(1)).sum(dim=2)  # [B, pos, H, d_head]
    w_o = p[pre + "attn.W_O"].reshape(-1, d_model)  # [H*d_head, d_model]
    attn_out: torch.Tensor = z.reshape(n_batch, n_pos, -1) @ w_o + p[pre + "attn.b_O"]
    return attn_out


def _mlp_all_pos(p: _Params, pre: str, resid: torch.Tensor) -> torch.Tensor:
    """ReLU MLP at all positions → mlp_out [B, pos, d_model] (to add to resid)."""
    pre_act = resid @ p[pre + "mlp.W_in"] + p[pre + "mlp.b_in"]
    mlp_out: torch.Tensor = torch.relu(pre_act) @ p[pre + "mlp.W_out"] + p[pre + "mlp.b_out"]
    return mlp_out


def _final_layer_last_pos(p: _Params, pre: str, resid: torch.Tensor) -> torch.Tensor:
    """Final-layer last-position block + unembed → logits [B, d_vocab_out].

    The last position attends to all positions (causal: j ≤ last ∀ j), so no mask
    is needed. Q/MLP/unembed are computed at the last position only. This is the
    body of ``fwd_last_pos`` parameterised by an input residual stream + layer
    prefix; at n_layers=1 with resid = embed+pos it is bit-equal to fwd_last_pos.
    """
    n_batch, n_pos, d_model = resid.shape
    w_q = p[pre + "attn.W_Q"]
    d_head = w_q.shape[-1]
    flat = resid.reshape(-1, d_model)
    w_k = p[pre + "attn.W_K"].permute(1, 0, 2).reshape(d_model, -1)
    w_v = p[pre + "attn.W_V"].permute(1, 0, 2).reshape(d_model, -1)
    k = (flat @ w_k).view(n_batch, n_pos, -1, d_head) + p[pre + "attn.b_K"]
    v = (flat @ w_v).view(n_batch, n_pos, -1, d_head) + p[pre + "attn.b_V"]
    x_last = resid[:, -1]  # [B, d_model]
    q = (x_last @ w_q.permute(1, 0, 2).reshape(d_model, -1)).view(n_batch, -1, d_head) + p[pre + "attn.b_Q"]
    scores = (q.unsqueeze(1) * k).sum(-1) / d_head**0.5  # [B, pos, H]
    z = (scores.softmax(dim=1).unsqueeze(-1) * v).sum(dim=1)  # [B, H, d_head]
    w_o = p[pre + "attn.W_O"].reshape(-1, d_model)
    resid_mid = x_last + z.reshape(n_batch, -1) @ w_o + p[pre + "attn.b_O"]
    pre_act = resid_mid @ p[pre + "mlp.W_in"] + p[pre + "mlp.b_in"]
    mlp_out = torch.relu(pre_act) @ p[pre + "mlp.W_out"] + p[pre + "mlp.b_out"]
    logits: torch.Tensor = (resid_mid + mlp_out) @ p["unembed.W_U"] + p["unembed.b_U"]
    return logits


def fwd_multilayer(p: _Params, x: torch.Tensor, n_layers: int) -> torch.Tensor:
    """Last-position logits of an n-layer, no-LN, ReLU, causal model.

    Layers 0..n−2 run a full causal forward at all positions; the final layer
    uses the last-position shortcut. Math-equal to ``model(x)[:, -1, :]``.
    """
    n_pos = x.shape[1]
    resid = embed_tokens(p["embed.W_E"], x) + p["pos_embed.W_pos"]  # [B, pos, d_model]
    if n_layers > 1:
        neg_mask = torch.full((n_pos, n_pos), float("-inf"), device=resid.device, dtype=resid.dtype).triu(1)
        for layer in range(n_layers - 1):
            pre = f"blocks.{layer}."
            resid = resid + _attn_all_pos(p, pre, resid, neg_mask)
            resid = resid + _mlp_all_pos(p, pre, resid)
    return _final_layer_last_pos(p, f"blocks.{n_layers - 1}.", resid)


def _select_forward(n_layers: int) -> Callable[[_Params, torch.Tensor], torch.Tensor]:
    """Return forward-pass function for the given model depth.

    Args:
        n_layers: Number of transformer blocks.

    Returns:
        Forward-pass function (fwd_last_pos for n_layers=1, fwd_multilayer otherwise).
    """
    if n_layers == 1:
        return fwd_last_pos
    return partial(fwd_multilayer, n_layers=n_layers)


def _batched_grad_fn(forward: Callable[[_Params, torch.Tensor], torch.Tensor] = fwd_last_pos) -> _BatchedFn:
    """Build a vmapped gradient function for the forward pass.

    Args:
        forward: Forward-pass function.

    Returns:
        Callable that computes gradients for all N seeds' parameters and activations.
    """

    def loss_fn(
        params_i: _Params, x: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        logits = forward(params_i, x)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(-1) == y).float().mean()
        return loss, (loss, acc)

    return vmap(grad(loss_fn, argnums=0, has_aux=True), in_dims=(0, None, None))


def _batched_eval_fn(forward: Callable[[_Params, torch.Tensor], torch.Tensor] = fwd_last_pos) -> _BatchedFn:
    """Build a vmapped evaluation function for loss/accuracy computation.

    Args:
        forward: Forward-pass function.

    Returns:
        Callable that computes loss and accuracy for all N seeds.
    """

    def eval_fn(params_i: _Params, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = forward(params_i, x)
        return F.cross_entropy(logits, y), (logits.argmax(-1) == y).float().mean()

    return vmap(eval_fn, in_dims=(0, None, None))


def _adamw_step(vst: VecState, grads: dict[str, torch.Tensor]) -> None:
    """Apply AdamW step to all parameters with seed-wise weight decay.

    wd_mult is shape [N] and broadcasts per-parameter. Hyperparameters are
    0-dim CUDA tensors to avoid Python→CUDA scalar conversions in the graph.

    Bias correction uses ``beta ** step_t`` computed on-GPU (capturable because
    ``step_t`` is a device tensor).  Using Python-float scalars here would bake
    the value from capture time as a constant node — the step would never advance
    inside the graph.

    ``addcmul_``/``add_(alpha=...)`` require Python scalars, so moments use
    explicit ``mul_(beta).add_(g * one_m_b)`` instead; this is not a style choice.

    Args:
        vst: Vectorized training state (parameters, moments, step counter).
        grads: Gradient dict with same keys and shapes as vst.params.
    """
    vst.step_t.add_(1.0)
    beta1, beta2, eps, lr = vst.beta1, vst.beta2, vst.eps, vst.lr
    one_m_b1 = 1.0 - beta1
    one_m_b2 = 1.0 - beta2
    bc1 = 1.0 - beta1**vst.step_t
    bc2 = 1.0 - beta2**vst.step_t
    eff_decay = lr * vst.wd_base * vst.fsm.wd_mult  # [N]

    for name in vst.params:
        g = grads[name]
        p = vst.params[name]
        # m = β₁·m + (1−β₁)·g ; v = β₂·v + (1−β₂)·g² — 0-dim-tensor coefficients
        # (addcmul_/add_ alpha/value require Python scalars, so use explicit ops).
        vst.m[name].mul_(beta1).add_(g * one_m_b1)
        vst.v[name].mul_(beta2).add_((g * g) * one_m_b2)
        p.mul_(1.0 - _bcast(eff_decay, p))
        m_hat = vst.m[name] / bc1
        v_hat_sqrt = (vst.v[name] / bc2).sqrt().add_(eps)
        p.sub_(lr * (m_hat / v_hat_sqrt))

# <<< source

# >>> source src/grokking/runtimes/cudagraph/vectorized.py:146-250 @1db9f078
class BatchedFSM:
    """GraphPhaseFSM generalised to N seeds: all state is shape [N] float32.

    step_ctr remains a scalar — all seeds advance in lockstep. update() is
    called only in the full graph; tick() is called in both graphs to keep
    the step clock exact under any replay cadence.

    ``wd_mult`` is shape ``[N]`` so the spike multiplier is independent per seed:
    a seed that reaches MEMORIZED earlier gets the boost earlier.  It is
    broadcast into the manual AdamW decay as ``_bcast(eff_decay, p)`` so the
    per-seed scale applies to every parameter tensor without per-seed Python loops.
    """

    def __init__(
        self,
        transitions: TransitionConfig,
        n_seeds: int,
        device: str,
        wd_boost: float = 1.0,
        extra_steps: int = 500,
    ) -> None:
        def vec(val: float = 0.0) -> torch.Tensor:
            return torch.full((n_seeds,), val, dtype=torch.float32, device=device)

        loss_th = float(transitions.memorized_train_loss)
        self._acc_th = float(transitions.memorizing_train_acc)
        self._loss_th = loss_th if loss_th > 0 else float("inf")
        self._mem_sustain = float(transitions.memorized_sustain_steps)
        self._onset_th = float(transitions.grokking_onset_test_acc)
        self._grok_th = float(transitions.grokked_test_acc)
        self._grok_sustain = float(transitions.grokked_sustain_steps)
        self._wd_boost = float(wd_boost)
        self._extra_steps = float(extra_steps)

        self.step_ctr = torch.tensor(0.0, device=device)  # scalar
        self.memorizing_latch = vec()
        self.mem_hold = vec()
        self.mem_start = vec()
        self.mem_latch = vec()
        self.grokking_latch = vec()
        self.grok_hold = vec()
        self.grok_start = vec()
        self.grok_latch = vec()
        self.grok_stamp = vec()
        self.done_latch = vec()
        self.wd_mult = vec(1.0)
        self.phase_code = vec()
        # Previous-step mem_latch, for detecting its rising edge in
        # _record_grad_metrics (the step the MEMORIZED grad is latched).
        self._mem_hold_prev = vec()

    def reset(self) -> None:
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
            self._mem_hold_prev,
        ):
            t.zero_()
        self.wd_mult.fill_(1.0)

    def tick(self) -> None:
        self.step_ctr.add_(1.0)

    def _sustain(
        self, cond: torch.Tensor, hold: torch.Tensor, start: torch.Tensor, sustain_steps: float
    ) -> torch.Tensor:
        rising = cond * (1.0 - hold)
        start.copy_(start * (1.0 - rising) + self.step_ctr * rising)
        hold.copy_(cond)
        return cond * ((self.step_ctr - start) >= sustain_steps).float()

    def update(self, train_acc: torch.Tensor, test_acc: torch.Tensor, train_loss: torch.Tensor) -> None:
        """All args shape [N]. Evaluation order: latest phase first (same as GraphPhaseFSM)."""
        prev_grok = self.grok_latch.clone()
        grok_cond = self.grokking_latch * (test_acc >= self._grok_th).float()
        fired = self._sustain(grok_cond, self.grok_hold, self.grok_start, self._grok_sustain)
        self.grok_latch.copy_(torch.maximum(self.grok_latch, fired))

        grok_rising = self.grok_latch * (1.0 - prev_grok)
        self.grok_stamp.copy_(self.grok_stamp * (1.0 - grok_rising) + self.step_ctr * grok_rising)
        done_cond = self.grok_latch * ((self.step_ctr - self.grok_stamp) >= self._extra_steps - 1.0).float()
        self.done_latch.copy_(torch.maximum(self.done_latch, done_cond))

        self.grokking_latch.copy_(
            torch.maximum(self.grokking_latch, self.mem_latch * (test_acc >= self._onset_th).float())
        )
        mem_cond = self.memorizing_latch * ((train_acc >= self._acc_th) & (train_loss < self._loss_th)).float()
        fired = self._sustain(mem_cond, self.mem_hold, self.mem_start, self._mem_sustain)
        self.mem_latch.copy_(torch.maximum(self.mem_latch, fired))
        self.memorizing_latch.copy_(torch.maximum(self.memorizing_latch, (train_acc >= self._acc_th).float()))

        active = self.mem_latch * (1.0 - self.done_latch)
        self.wd_mult.copy_(1.0 + (self._wd_boost - 1.0) * active)
        self.phase_code.copy_(self.memorizing_latch + self.mem_latch + self.grokking_latch + self.grok_latch)

# <<< source

# >>> source src/grokking/runtimes/cudagraph/vectorized.py:82-139 @1db9f078
# Per-matrix Frobenius norms and |w|-distribution entropies are computed IN the
# full graph (extra compute, zero extra sync) and recorded into static_row at
# every metric step — same resolution and column set as the single-seed trainer
# (cudagraph_capture / metrics.ScalarMetrics). Param name → norm column.
_NORM_KEYS: dict[str, str] = {
    "embed.W_E": "norm_W_E",
    "pos_embed.W_pos": "norm_W_pos",
    "blocks.0.attn.W_Q": "norm_W_Q",
    "blocks.0.attn.W_K": "norm_W_K",
    "blocks.0.attn.W_V": "norm_W_V",
    "blocks.0.attn.W_O": "norm_W_O",
    "blocks.0.mlp.W_in": "norm_W_in",
    "blocks.0.mlp.W_out": "norm_W_out",
    "unembed.W_U": "norm_W_U",
}
# Matrices for which a per-matrix |w|-distribution entropy is logged.
_ENTROPY_KEYS: dict[str, str] = {
    "embed.W_E": "entropy_W_E",
    "blocks.0.mlp.W_in": "entropy_W_in",
    "blocks.0.mlp.W_out": "entropy_W_out",
    "unembed.W_U": "entropy_W_U",
}
# Per-matrix gradient ℓ₂ norms (computed in-graph from the vmapped grads dict).
_GRAD_NORM_KEYS: dict[str, str] = {
    "embed.W_E": "grad_norm_W_E",
    "blocks.0.mlp.W_in": "grad_norm_W_in",
    "blocks.0.mlp.W_out": "grad_norm_W_out",
}
# Per-matrix raw exp_avg_sq ℓ₂ norms ‖v‖₂ (canonical, no bias correction).
_VHAT_NORM_KEYS: dict[str, str] = {
    "embed.W_E": "vhat_norm_W_E",
    "blocks.0.mlp.W_in": "vhat_norm_W_in",
    "blocks.0.mlp.W_out": "vhat_norm_W_out",
}

# Static-row layout: base training/FSM scalars, then per-matrix norms, then the
# per-matrix entropies, the two global aggregates, then the gradient-geometry
# block. Order is fixed here and consumed positionally by _write_chunk.
FIELD_NAMES: tuple[str, ...] = (
    "train_loss",
    "train_acc",
    "test_loss",
    "test_acc",
    "phase_code",
    "wd_mult",
    *_NORM_KEYS.values(),
    *_ENTROPY_KEYS.values(),
    "weight_entropy",
    "total_param_norm",
    # ── gradient geometry (computed in-graph from grads / Adam v) ──────────────
    "grad_norm",
    *_GRAD_NORM_KEYS.values(),
    *_VHAT_NORM_KEYS.values(),
    "vhat_norm_total",
    "c_eff_W_in",
    "grad_cos_sim_mem",
)
_FIELD_IDX = {name: i for i, name in enumerate(FIELD_NAMES)}
# <<< source

# >>> source src/grokking/runtimes/cudagraph/vectorized.py:725-863 @1db9f078
def _abs_moments(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-seed moments (Σ|w|, Σ|w|log|w|) for entropy calculation.

    The ``torch.where`` zero-guard is required for the same reason as in
    ``_entropy_of`` (capture.py): ``log(0) = -inf`` and ``-inf * 0 = NaN``
    even though the contribution should be zero.  This function returns the raw
    moments; call ``_entropy_from_moments`` to obtain the entropy value.

    Args:
        w: Weight tensor of shape [N, *].

    Returns:
        Tuple of (total_abs, weighted_log_abs) for entropy: H = log(tot) - wlog/tot.
    """
    aw = w.reshape(w.shape[0], -1).abs()
    tot = aw.sum(dim=1)
    wlog = (aw * torch.where(aw > 0, aw.log(), torch.zeros_like(aw))).sum(dim=1)
    return tot, wlog


def _entropy_from_moments(tot: torch.Tensor, wlog: torch.Tensor) -> torch.Tensor:
    """Compute Shannon entropy from moments.

    Args:
        tot: Sum of absolute values.
        wlog: Sum of |w| log|w| with zero-guard.

    Returns:
        Entropy in nats.
    """
    log_tot = torch.where(tot > 0, tot.log(), torch.zeros_like(tot))
    return log_tot - wlog / (tot + 1e-12)


def _record_weight_metrics(vst: VecState) -> None:
    """Compute per-matrix norms/entropies for all N seeds and record to static_row.

    Fused pass over all parameters: per-matrix Frobenius norms, per-matrix
    entropies, and global weight_entropy / total_param_norm. Graph-safe.

    Global weight_entropy accumulates moments across all parameters in a single
    loop so the whole-model entropy is consistent with a single flat reduction,
    not a sum of per-matrix entropies (which would be a different quantity).

    Args:
        vst: Vectorized training state (row filled in-place).
    """
    row = vst.static_row
    n = vst.n_seeds
    sq_sum = torch.zeros(n, device=row.device)
    g_tot = torch.zeros(n, device=row.device)
    g_wlog = torch.zeros(n, device=row.device)
    entropy_names = set(_ENTROPY_KEYS)
    for name in vst.params:
        flat = vst.params[name].reshape(n, -1)
        sq_sum = sq_sum + flat.pow(2).sum(dim=1)
        tot, wlog = _abs_moments(flat)
        g_tot = g_tot + tot
        g_wlog = g_wlog + wlog
        if name in _NORM_KEYS:
            row[:, _FIELD_IDX[_NORM_KEYS[name]]].copy_(flat.norm(2, dim=1))
        if name in entropy_names:
            row[:, _FIELD_IDX[_ENTROPY_KEYS[name]]].copy_(_entropy_from_moments(tot, wlog))
    row[:, _FIELD_IDX["weight_entropy"]].copy_(_entropy_from_moments(g_tot, g_wlog))
    row[:, _FIELD_IDX["total_param_norm"]].copy_(sq_sum.sqrt())


def _record_grad_metrics(vst: VecState, grads: dict[str, torch.Tensor]) -> None:
    """Compute gradient geometry metrics for all N seeds and record to static_row.

    Global and per-matrix gradient norms, Adam v̂ norms, cosine similarity vs
    memorized gradient, and effective update coefficient. Graph-safe reductions.

    ``mem_grad`` is latched at the MEMORIZED rising edge via a branchless
    ``rising = mem_latch * (1 - _mem_hold_prev)`` factor; at all other steps the
    stored gradient is preserved unchanged.  ``grad_cos_sim`` measures the angle
    between the current gradient and the gradient at MEMORIZED onset — not
    between consecutive steps as in the single-seed trainer.

    Must be called in the full graph body where ``grads`` are still populated and
    ``fsm.mem_latch`` reflects the current step (after ``fsm.update()`` in the
    same graph, or before if update comes later in the ordering).

    Args:
        vst: Vectorized training state (row filled in-place).
        grads: Gradient dict [N, *shape] from vmapped forward pass.
    """
    row = vst.static_row
    n = vst.n_seeds
    idx = _FIELD_IDX

    names = list(vst.params)

    # MEMORIZED rising edge → branchless latch factors (broadcast scalars per seed).
    rising = vst.fsm.mem_latch * (1.0 - vst.fsm._mem_hold_prev)  # [N]
    vst.fsm._mem_hold_prev.copy_(vst.fsm.mem_latch)
    keep = 1.0 - rising  # [N]

    # Per-param flat [N, -1] views; reductions run as multi-tensor _foreach kernels
    # (one kernel each over all 14 params) instead of a 14-iteration Python loop
    # that would lower to ~14 separate nodes per statistic inside the graph.
    g_flats = [grads[k].reshape(n, -1) for k in names]
    v_flats = [vst.v[k].reshape(n, -1) for k in names]
    mg_list = [vst.mem_grad[k] for k in names]

    # mem_grad latch (branchless): mem_grad = mem_grad*keep + g*rising, fused
    # across all params. _foreach_addcmul_(self, t1, t2, scalar) needs a scalar,
    # so apply the per-seed broadcast factors via _foreach_mul_ + _foreach_add_.
    torch._foreach_mul_(mg_list, [_bcast(keep, mg) for mg in mg_list])
    g_scaled = torch._foreach_mul([grads[k] for k in names], [_bcast(rising, mg) for mg in mg_list])
    torch._foreach_add_(mg_list, g_scaled)
    mg_flats = [mg.reshape(n, -1) for mg in mg_list]

    # Per-param per-seed reductions, stacked → [K, N], summed over K. (Per-seed
    # dim=1 reductions can't use _foreach_norm, which lacks a dim arg.)
    gn_sq = torch.stack([gf.pow(2).sum(dim=1) for gf in g_flats])  # [K, N]
    # Canonical convention (metrics.py:185-201, capture.py:608-612): vhat_norm
    # is the *raw* exp_avg_sq Frobenius norm ‖v‖₂ = √(Σ v²) — NO bias correction,
    # L2-of-v (not L1-of-√v̂). Matches the eager/single-seed columns so c_eff/vhat
    # are comparable across runtimes. vv_sq below is Σ v² (the squared ‖v‖₂).
    vv_sq = torch.stack([vf.pow(2).sum(dim=1) for vf in v_flats])  # [K, N] = ‖v‖₂²
    dot = torch.stack([(gf * mf).sum(dim=1) for gf, mf in zip(g_flats, mg_flats, strict=True)])  # [K, N]
    mem_sq = torch.stack([mf.pow(2).sum(dim=1) for mf in mg_flats])  # [K, N]

    for name in _GRAD_NORM_KEYS:
        row[:, idx[_GRAD_NORM_KEYS[name]]].copy_(gn_sq[names.index(name)].sqrt())
    for name in _VHAT_NORM_KEYS:
        row[:, idx[_VHAT_NORM_KEYS[name]]].copy_(vv_sq[names.index(name)].sqrt())

    sq = gn_sq.sum(dim=0)  # [N] Σ_k ‖g_k‖²
    row[:, idx["grad_norm"]].copy_(sq.sqrt())
    # vhat_norm_total = ‖exp_avg_sq‖₂ over all params = √(Σ_k Σ v²) (metrics.py:305).
    row[:, idx["vhat_norm_total"]].copy_(vv_sq.sum(dim=0).sqrt())
    # c_eff = ‖g_W_in‖ / √(‖v_W_in‖₂) — extra sqrt on the raw vhat_norm, matching
    # metrics.py:359 / capture.py:612.
    row[:, idx["c_eff_W_in"]].copy_(row[:, idx["grad_norm_W_in"]] / (row[:, idx["vhat_norm_W_in"]].sqrt() + 1e-12))
    row[:, idx["grad_cos_sim_mem"]].copy_(dot.sum(dim=0) / (sq.sqrt() * mem_sq.sum(dim=0).sqrt() + 1e-12))
    # (W_in grad for the eager effective-rank SVD is read directly from the graph
    # buffer via vst.grad_W_in_ref in the replay loop — no per-step in-graph copy.)
# <<< source
