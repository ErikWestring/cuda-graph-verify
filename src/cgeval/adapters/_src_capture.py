"""CUDA-graph trainer, capture side, pasted verbatim from the reference trainer (see source_excerpts.toml)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from torch.cuda import _POOL_HANDLE

from cgeval.adapters._src_train_loop import setup_determinism
from cgeval.adapters.source_config import ExperimentConfig, TrainingScheduleConfig
from cgeval.core._src_data import make_dataset
from cgeval.core._src_fsm import GraphPhaseFSM
from cgeval.core._src_model import make_model, unwrap_model
from cgeval.core._src_onehot_embed import use_onehot_embed

# >>> source src/grokking/runtimes/cudagraph/capture.py:42-573 @1db9f078
FIELD_NAMES = [
    # ── core ──────────────────────────────────────────────────────────────────
    "train_loss",
    "train_acc",
    "test_loss",
    "test_acc",
    "param_norm",
    "gen_gap",
    "grad_norm",
    # ── per-matrix weight norms ───────────────────────────────────────────────
    "norm_W_E",
    "norm_W_pos",
    "norm_W_Q",
    "norm_W_K",
    "norm_W_V",
    "norm_W_O",
    "norm_W_in",
    "norm_W_out",
    "norm_W_U",
    # ── per-matrix gradient norms (before zero_grad) ──────────────────────────
    "grad_norm_W_E",
    "grad_norm_W_in",
    "grad_norm_W_out",
    # ── AdamW second-moment norms ─────────────────────────────────────────────
    "vhat_norm_W_E",
    "vhat_norm_W_in",
    "vhat_norm_W_out",
    "vhat_norm_total",
    # ── optimizer consistency ─────────────────────────────────────────────────
    "c_eff_W_in",
    # ── weight entropy (global + per key matrix) ──────────────────────────────
    "weight_entropy",
    "entropy_W_E",
    "entropy_W_in",
    "entropy_W_out",
    "entropy_W_U",
    # ── gradient geometry ─────────────────────────────────────────────────────
    "grad_cos_sim",
    # ── WD-spike multiplier + in-graph FSM phase index (0..4) ─────────────────
    "wd_mult",
    "phase_code",
]
WD_MULT_IDX = FIELD_NAMES.index("wd_mult")
PHASE_CODE_IDX = FIELD_NAMES.index("phase_code")
TEST_ACC_IDX = FIELD_NAMES.index("test_acc")
# Contiguous FIELD_NAMES blocks written with one fused copy instead of N scalar
# writes (each scalar write is its own kernel inside the graph; see the
# kernel-fusion notes in _record_eval_and_metrics / docs/cudagraph.md).
_NORM_SLICE = slice(FIELD_NAMES.index("norm_W_E"), FIELD_NAMES.index("norm_W_U") + 1)
_VHAT_SLICE = slice(FIELD_NAMES.index("vhat_norm_W_E"), FIELD_NAMES.index("vhat_norm_W_out") + 1)

WARMUP_STEPS = 10
# Dense (every-step) FFT frames are bounded so the buffer stays finite for
# arbitrarily long runs; the window closes at GROKKED + extra anyway.
DENSE_FRAME_CAP = 8000
_KEY_MATRICES = (
    "embed.W_E",
    "pos_embed.W_pos",
    "blocks.0.attn.W_Q",
    "blocks.0.attn.W_K",
    "blocks.0.attn.W_V",
    "blocks.0.attn.W_O",
    "blocks.0.mlp.W_in",
    "blocks.0.mlp.W_out",
    "unembed.W_U",
)
# Short names, same order — and the same order as the norm_* FIELD_NAMES block,
# which _record_eval_and_metrics relies on for its fused block copy.
_KEY_SHORT = tuple(k.rsplit(".", 1)[-1] for k in _KEY_MATRICES)


# ### CHANGE_PROHIBITED: CUDA-graph capture context manager and config preflight validator ###
def validate_config_for_cudagraph(
    cfg: ExperimentConfig,
    *,
    allow_multilayer: bool = False,
    check_schedule_defaults: bool = True,
    allow_early_stop: bool = False,
) -> None:
    """Reject any config whose semantics the graph trainer cannot honor.

    The WD-spike bug class: a config key silently accepted but not implemented.
    Everything not listed as supported must raise, loudly, before training.

    Raising here is intentional even for keys that seem harmless: silently
    accepting an unsupported key is the exact class of bug that caused the
    hook-flags regression (75 steps/s, §3 of docs/cudagraph.md).  If a feature
    is deliberately ignored by the graph trainer it must be stripped with a
    comment (like ``use_attn_result`` in ``build_state``), not silently passed.

    ``allow_multilayer`` lets the vectorized runtimes (which instrument every
    layer) accept n_layers>1; the single-seed runtime keeps it False because its
    per-matrix metrics track layer 0 only. ``check_schedule_defaults=False`` lets
    the adjudication runtime opt out of the canonical-schedule check (it supports
    StableMax loss / ⊥AdamW variants / subspace-WD); the universal hard-floor
    checks below ALWAYS run, including for the adj path.

    Two sections:
      * Universal — hard floors every cudagraph runtime shares (shapes, dtype,
        eval/clip/intervention bans, FFT cadence, label_smoothing). Always run.
      * Canonical-schedule — gated by ``check_schedule_defaults``. Fails *closed*:
        every ``schedule.*`` field NOT on the supported whitelist must equal its
        default, so a schema field added later raises until explicitly whitelisted.
    """
    problems: list[str] = []

    # ── Universal hard-floor checks (always run, incl. the adj opt-out path) ──────
    if not allow_multilayer and cfg.model.n_layers != 1:
        problems.append(
            "n_layers must be 1 for the single-seed cudagraph runtime "
            "(per-matrix metrics track layer 0 only); "
            f"got {cfg.model.n_layers} — use a vectorized runtime for depth >1"
        )
    if cfg.training.batch_size != "full":
        problems.append(f"batch_size must be 'full' (got {cfg.training.batch_size})")
    if cfg.training.dtype != "float32":
        problems.append(f"dtype must be float32 (got {cfg.training.dtype})")
    if not allow_early_stop and (cfg.training.early_stop_post_grok_steps or cfg.training.early_stop_min_steps):
        problems.append("early stopping is not supported (runs to total_steps)")
    if cfg.model.attn_only:
        problems.append("attn_only models are not supported (metrics reference the MLP)")
    if cfg.optimizer.gradient_clip is not None:
        problems.append("optimizer.gradient_clip is not supported")
    if cfg.intervention.enabled:
        problems.append("interventions are not supported")
    if cfg.transitions.memorized_grad_cos_sustain > 0:
        problems.append("transitions.memorized_grad_cos_sustain > 0 is not supported")
    # label_smoothing is implemented by NO cudagraph runtime (not the canonical
    # CE path, not the adj StableMax/CE path) — checked universally so the adj
    # opt-out (check_schedule_defaults=False) can't drop it silently.
    if cfg.schedule.loss.label_smoothing != 0.0:
        problems.append(
            f"schedule.loss.label_smoothing must be 0 (got {cfg.schedule.loss.label_smoothing}); "
            "no cudagraph runtime applies label smoothing"
        )
    # FFT frames are copied out only on full-graph (metrics) steps, so every FFT
    # cadence must land on a metrics step — otherwise frames would silently be
    # skipped (the config-drop bug class this validator exists to kill).
    lg = cfg.logging
    if lg.metrics_every > 1:
        for name in ("sparse_fft_every", "fft_every_long"):
            if getattr(lg, name) % lg.metrics_every:
                problems.append(
                    f"logging.{name} ({getattr(lg, name)}) must be a multiple of "
                    f"logging.metrics_every ({lg.metrics_every})"
                )

    # ── Canonical-schedule checks (gated; the adj path opts out) ─────────────────
    if check_schedule_defaults:
        # The single-seed / plain-vec / ln runtimes always build a plain AdamW
        # (capture.build_state, vectorized/ln _adamw_step) — any ⊥AdamW/signsgd
        # variant would run as ordinary AdamW and silently produce wrong math.
        # Only the adj runtime (which opts out here) implements the perp variants.
        if cfg.optimizer.variant != "adamw":
            problems.append(
                f"optimizer.variant must be 'adamw' (got {cfg.optimizer.variant}); "
                "this runtime always builds plain AdamW — use the cg_vec_adj runtime "
                "for ⊥AdamW / signsgd variants"
            )
        # Fail-closed whitelist: every schedule.* sub-field NOT supported by this
        # runtime must equal its default. wd_spike is the only non-default schedule
        # feature the canonical runtimes honour (validated separately below); any
        # other field — including ones added to the schema after this code — raises
        # the moment it diverges from default.
        defaults = TrainingScheduleConfig()
        _supported_schedule_fields = frozenset({"wd_spike"})
        for name in TrainingScheduleConfig.model_fields:
            if name in _supported_schedule_fields:
                continue
            if getattr(cfg.schedule, name) != getattr(defaults, name):
                problems.append(f"schedule.{name} differs from default (not supported)")

    spike = cfg.schedule.wd_spike
    if spike.enabled and (spike.mode != "phase" or spike.start_phase != "MEMORIZED" or spike.end_phase != "GROKKED"):
        problems.append(
            "wd_spike supports only mode=phase, start_phase=MEMORIZED, end_phase=GROKKED "
            f"(got mode={spike.mode}, {spike.start_phase}->{spike.end_phase})"
        )
    if problems:
        raise ValueError(
            "Config not supported by the cudagraph runtime (use runtime: pytorch):\n  - " + "\n  - ".join(problems)
        )


@dataclass
class GraphState:
    """Everything the capture references; all tensors live at fixed addresses."""

    model: torch.nn.Module
    optimizer: torch.optim.AdamW
    trainable_params: list[torch.nn.Parameter]
    named: dict[str, torch.Tensor]  # key-matrix references (W_E, W_in, ...)
    train_in: torch.Tensor
    train_lbl: torch.Tensor
    test_in: torch.Tensor
    test_lbl: torch.Tensor
    fsm: GraphPhaseFSM
    spike_enabled: bool
    decay_scale: float  # lr * weight_decay, folded at build time
    # GPU buffers (allocated in alloc_buffers)
    static_flat: torch.Tensor = field(init=False)
    metrics_storage: torch.Tensor = field(init=False)
    fft_flat: torch.Tensor = field(init=False)
    fft_storage: torch.Tensor = field(init=False)
    dft_re: torch.Tensor = field(init=False)
    dft_im: torch.Tensor = field(init=False)
    grad_flat_buf: torch.Tensor = field(init=False)
    prev_grad_flat: torch.Tensor = field(init=False)
    param_flat_buf: torch.Tensor = field(init=False)  # flat view of all params, refreshed per metrics step
    param_offsets: list[tuple[int, int]] = field(init=False)
    vhat: dict[str, torch.Tensor] = field(init=False)  # key matrices, set after warmup
    vhat_all: list[torch.Tensor] = field(init=False)  # every param's exp_avg_sq
    max_fft_frames: int = field(init=False)


def build_state(cfg: ExperimentConfig, seed: int, device: str) -> GraphState:
    """Model, data, optimizer, FSM — mirroring runner.run_single's setup exactly."""
    setup_determinism(seed, cfg.training)

    train_ds, test_ds = make_dataset(cfg.task)
    # The graph never reads hook activations (FFT comes from W_E @ W_in), so
    # drop use_attn_result/use_hook_mlp_in: those TransformerLens paths cost
    # ~2.5x per step (the 200 -> 75 steps/s regression vs the old trainer,
    # which silently ignored both flags). Weights/init are unaffected.
    model_cfg = cfg.model
    if model_cfg.use_attn_result or model_cfg.use_hook_mlp_in:
        model_cfg = model_cfg.model_copy(update={"use_attn_result": False, "use_hook_mlp_in": False})
    model = make_model(
        model_cfg,
        cfg.task,
        seed=seed,
        device=device,
        compile=cfg.training.compile,
        compile_mode=cfg.training.compile_mode,
    )
    raw = unwrap_model(model)
    # one-hot GEMM embed: W_E[x]'s backward is indexing_backward (sort), ~25% of a 1L step.
    # Same W_E Parameter, swapped before the optimizer exists, so init/RNG/state_dict are unchanged.
    use_onehot_embed(raw)
    np_ = dict(raw.named_parameters())
    named: dict[str, torch.Tensor] = {k.rsplit(".", 1)[-1]: np_[k] for k in _KEY_MATRICES}

    spike = cfg.schedule.wd_spike
    o = cfg.optimizer
    # With the spike enabled, decoupled WD is applied manually inside the graph
    # (x fsm.wd_mult); the optimizer's own decay is zeroed to avoid double-counting.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=o.lr,
        weight_decay=0.0 if spike.enabled else o.weight_decay,
        betas=(o.beta1, o.beta2),
        eps=o.eps,
        capturable=True,
    )
    fsm = GraphPhaseFSM(
        cfg.transitions,
        device=device,
        wd_boost=spike.multiplier if spike.enabled else 1.0,
        extra_steps=spike.end_phase_extra_steps,
    )
    st = GraphState(
        model=model,
        optimizer=optimizer,
        trainable_params=[q for q in model.parameters() if q.requires_grad],
        named=named,
        train_in=train_ds.inputs.to(device),
        train_lbl=train_ds.labels.to(device),
        test_in=test_ds.inputs.to(device),
        test_lbl=test_ds.labels.to(device),
        fsm=fsm,
        spike_enabled=spike.enabled,
        decay_scale=o.lr * o.weight_decay,
    )
    alloc_buffers(st, cfg, device)
    return st


def alloc_buffers(st: GraphState, cfg: ExperimentConfig, device: str) -> None:
    p = cfg.task.modulus
    d_mlp = cfg.model.d_mlp
    n_freqs = p // 2 + 1
    total_steps = cfg.training.total_steps

    st.static_flat = torch.zeros(len(FIELD_NAMES), device=device)
    st.metrics_storage = torch.zeros((total_steps, len(FIELD_NAMES)), device=device)

    # FFT storage: dense (every step) through the transition window, bounded by
    # DENSE_FRAME_CAP, then sparse every sparse_fft_every (see cudagraph_trainer).
    st.max_fft_frames = total_steps // cfg.logging.sparse_fft_every + DENSE_FRAME_CAP + 2
    st.fft_flat = torch.zeros((d_mlp, n_freqs), device=device)
    st.fft_storage = torch.zeros((st.max_fft_frames, d_mlp, n_freqs), device=device)

    # DFT matrices: |rfft(x)|^2 = (x@Re)^2 + (x@Im)^2 — cuFFT is not capturable,
    # this matmul equivalent is. Matches np.fft.rfft power (norm=None).
    k = torch.arange(n_freqs, device=device).float()
    n = torch.arange(p, device=device).float()
    phase = 2 * torch.pi * n.unsqueeze(1) * k.unsqueeze(0) / p
    st.dft_re = phase.cos()
    st.dft_im = -phase.sin()

    n_total = sum(q.numel() for q in st.trainable_params)
    st.grad_flat_buf = torch.zeros(n_total, device=device)
    st.prev_grad_flat = torch.zeros(n_total, device=device)
    # Whole-model statistics (param_norm, weight_entropy) run as single-kernel
    # reductions over this flat copy instead of a ~14-iteration Python loop per
    # statistic. Inside a captured graph every loop iteration is a separate
    # kernel node forever; flattening once (14 small D2D copies) and reducing
    # once is both fewer nodes and more memory-coherent. (~228K floats = 0.9 MB.)
    st.param_flat_buf = torch.zeros(n_total, device=device)
    st.param_offsets = []
    offset = 0
    for q in st.trainable_params:
        st.param_offsets.append((offset, offset + q.numel()))
        offset += q.numel()


def warmup_and_restore(st: GraphState) -> None:
    """Run real steps to materialise optimizer state and warm kernels, then
    restore weights/optimizer/FSM so capture starts at a clean step 0."""
    saved_init = {name: q.data.clone() for name, q in st.model.named_parameters()}

    for _ in range(WARMUP_STEPS):
        st.optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(st.model(st.train_in)[:, -1, :], st.train_lbl).backward()
        if st.spike_enabled:  # warm the manual-WD kernels too
            with torch.no_grad():
                decay = 1.0 - st.decay_scale * st.fsm.wd_mult
                for q in st.trainable_params:
                    q.mul_(decay)
        st.optimizer.step()
    with torch.no_grad():
        _ = st.model(st.test_in)  # compile/warm the test shape before capture
    st.optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    # Restore in-place (same tensor addresses — the graph will reference these),
    # zero all optimizer state (incl. the capturable step counter), reset the FSM.
    for name, q in st.model.named_parameters():
        q.data.copy_(saved_init[name])
    for state in st.optimizer.state.values():
        for v in state.values():
            v.zero_()
    st.fsm.reset()
    torch.cuda.synchronize()

    # Capture invariant: grads must be None so backward records direct writes.
    assert all(q.grad is None for q in st.trainable_params), (
        "grads must be None entering capture (warmup must end with zero_grad(set_to_none=True))"
    )
    st.vhat = {key: st.optimizer.state[w]["exp_avg_sq"] for key, w in st.named.items() if w in st.optimizer.state}
    st.vhat_all = [st.optimizer.state[q]["exp_avg_sq"] for q in st.trainable_params if q in st.optimizer.state]


def capture_graph(st: GraphState) -> torch.cuda.CUDAGraph:
    """Capture the *full* step: train + every metric + FFT + phase FSM.

    With ``logging.metrics_every > 1`` this graph replays only on metric steps
    (plus dense windows and checkpoint boundaries); the steps in between replay
    the light graph from :func:`capture_train_graph`. Both graphs operate on the
    same parameter/optimizer/FSM tensors, so interleaving them is equivalent to
    a single-graph run for the training trajectory — the metric sections after
    ``optimizer.step()`` only *read* weights (verified bit-exactly by
    test_cadence_replay_matches_full in tests/test_cudagraph_capture.py).
    """
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        # Tick first: fsm.step_ctr is the on-GPU step clock that makes the FSM's
        # sustain windows step-based (not update-based), so the FSM stays exact
        # under any replay cadence. Both graphs tick; only this one updates.
        st.fsm.tick()
        train_logits = st.model(st.train_in)[:, -1, :]
        train_loss = F.cross_entropy(train_logits, st.train_lbl)
        train_loss.backward()

        # Decoupled WD x fsm.wd_mult (set at the end of the previous full replay —
        # the same lag as the production runner's apply-then-update ordering).
        if st.spike_enabled:
            with torch.no_grad():
                decay = 1.0 - st.decay_scale * st.fsm.wd_mult
                for q in st.trainable_params:
                    q.mul_(decay)

        st.optimizer.step()
        with torch.no_grad():
            grad_norm = _record_grad_metrics(st)
        st.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            _record_eval_and_metrics(st, train_logits, train_loss, grad_norm)
    return g


def capture_train_graph(st: GraphState, pool: _POOL_HANDLE) -> torch.cuda.CUDAGraph:
    """Capture the *light* step: training only, zero metric work.

    Why a second graph instead of branching inside one: CUDA graphs are static —
    no data-dependent control flow — so "skip metrics on most steps" can only be
    expressed as two graphs with the host choosing which to replay (a step-index
    decision, no GPU sync). The metric work (test eval + norms + entropy + FFT +
    FSM) is ~37%% of the full step, so at metrics_every=5 this buys ~1.4x.

    Must be captured *after* the full graph:
      - ``pool`` (= full_graph.pool()) shares one memory pool between the graphs;
        they never run concurrently, so sharing is safe and avoids a second
        multi-hundred-MB activation pool.
      - backward() here records into its own grad buffers (allocated from the
        shared pool, distinct from the full graph's): each graph's optimizer.step
        was captured against its own backward's buffers, so both are internally
        consistent on every replay.
      - the capture-entry invariant (grads None -> backward records direct
        writes, not accumulation) holds because the full graph's body ends with
        zero_grad(set_to_none=True).

    The train section is op-for-op identical to the full graph's: same shapes,
    same kernels under deterministic mode, hence a bit-identical weight
    trajectory whichever graph replays a given step.
    """
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool):
        st.fsm.tick()  # keep the step clock advancing on light steps
        train_logits = st.model(st.train_in)[:, -1, :]
        train_loss = F.cross_entropy(train_logits, st.train_lbl)
        train_loss.backward()
        # wd_mult is whatever the last *full* replay computed — production has
        # the same quantisation: its spike multiplier also only changes at
        # logged/evaluated steps.
        if st.spike_enabled:
            with torch.no_grad():
                decay = 1.0 - st.decay_scale * st.fsm.wd_mult
                for q in st.trainable_params:
                    q.mul_(decay)
        st.optimizer.step()
        st.optimizer.zero_grad(set_to_none=True)
    return g


def _record_grad_metrics(st: GraphState) -> torch.Tensor:
    """Per-matrix grad norms + cosine similarity vs previous step. Returns grad norm."""
    s = st.static_flat
    s[FIELD_NAMES.index("grad_norm_W_E")] = st.named["W_E"].grad.norm()
    s[FIELD_NAMES.index("grad_norm_W_in")] = st.named["W_in"].grad.norm()
    s[FIELD_NAMES.index("grad_norm_W_out")] = st.named["W_out"].grad.norm()

    for q, (start, end) in zip(st.trainable_params, st.param_offsets):
        st.grad_flat_buf[start:end].copy_(q.grad.reshape(-1))
    dot = (st.grad_flat_buf * st.prev_grad_flat).sum()
    norm_cur: torch.Tensor = st.grad_flat_buf.norm()
    norm_prev = st.prev_grad_flat.norm()
    s[FIELD_NAMES.index("grad_cos_sim")] = dot / (norm_cur * norm_prev + 1e-12)
    st.prev_grad_flat.copy_(st.grad_flat_buf)
    return norm_cur


def _entropy_of(abs_w: torch.Tensor) -> torch.Tensor:
    """Graph-safe Shannon entropy of |w| (nats): H = log(Z) - sum(|w| log|w|)/Z.

    The torch.where guards make 0-weights contribute 0 (lim x->0 of x log x)
    without NaNs; branchless, so capturable.
    """
    tot = abs_w.sum()
    wlog = (abs_w * torch.where(abs_w > 0, abs_w.log(), torch.zeros_like(abs_w))).sum()
    log_tot = torch.where(tot > 0, tot.log(), torch.zeros_like(tot))
    return log_tot - wlog / (tot + 1e-12)


def _record_eval_and_metrics(
    st: GraphState, train_logits: torch.Tensor, train_loss: torch.Tensor, grad_norm: torch.Tensor
) -> None:
    """Test eval + every weight statistic + FFT + FSM, recorded into static_flat.

    Kernel-fusion notes (this section was ~100 tiny kernels as naive Python
    loops; inside a replayed graph each one is a node executed every metrics
    step forever, and at ~5 us/kernel they dominated the metric cost):
      - whole-model statistics (param_norm, weight_entropy) reduce over one
        flat copy of all params instead of looping per tensor;
      - the 9 per-matrix weight norms run as one torch._foreach_norm multi-
        tensor kernel + one fused block copy into the contiguous FIELD_NAMES
        slice (same for the 3 vhat norms);
      - vhat_norm_total uses the two-level-norm identity
        ||x|| = ||(||x_1||, ..., ||x_k||)|| on the foreach results.
    """
    s, named = st.static_flat, st.named
    idx = FIELD_NAMES.index

    # Full-batch eval on the held-out split. This is the single biggest metric
    # cost (the test split is ~2.3x the train split at train_fraction=0.3) —
    # the reason the light/full graph split (metrics_every) exists at all.
    test_logits = st.model(st.test_in)[:, -1, :]
    test_loss = F.cross_entropy(test_logits, st.test_lbl)
    train_acc = (train_logits.argmax(-1) == st.train_lbl).float().mean()
    test_acc = (test_logits.argmax(-1) == st.test_lbl).float().mean()

    # One flat snapshot of all params; every whole-model reduction reads it.
    for q, (start, end) in zip(st.trainable_params, st.param_offsets):
        st.param_flat_buf[start:end].copy_(q.data.reshape(-1))
    s[idx("param_norm")] = st.param_flat_buf.norm()
    s[idx("weight_entropy")] = _entropy_of(st.param_flat_buf.abs())

    # Per-matrix weight norms: one multi-tensor kernel, one block write.
    # _KEY_MATRICES order matches the norm_* FIELD_NAMES block by construction.
    mat_norms = torch._foreach_norm(tuple(named[k] for k in _KEY_SHORT))
    s[_NORM_SLICE].copy_(torch.stack(mat_norms))

    vhat_norms = torch._foreach_norm((st.vhat["W_E"], st.vhat["W_in"], st.vhat["W_out"]))
    s[_VHAT_SLICE].copy_(torch.stack(vhat_norms))
    all_vhat_norms = torch._foreach_norm(tuple(st.vhat_all))
    s[idx("vhat_norm_total")] = torch.stack(all_vhat_norms).norm()
    s[idx("c_eff_W_in")] = s[idx("grad_norm_W_in")] / (s[idx("vhat_norm_W_in")].sqrt() + 1e-12)

    # Per-matrix entropies: 4 matrices of different shapes — left as a small
    # loop (a padded batch would obscure the math for ~0.1 ms; not worth it).
    for key in ("W_E", "W_in", "W_out", "W_U"):
        s[idx(f"entropy_{key}")] = _entropy_of(named[key].abs())

    # FFT via DFT matmuls; W_E[:p] excludes the '=' token (d_vocab = p+1).
    p = st.dft_re.shape[0]
    tok_acts = (named["W_E"][:p] @ named["W_in"]).T  # [d_mlp, p], already float32
    st.fft_flat.copy_((tok_acts @ st.dft_re) ** 2 + (tok_acts @ st.dft_im) ** 2)

    s[idx("train_loss")] = train_loss
    s[idx("train_acc")] = train_acc
    s[idx("test_loss")] = test_loss
    s[idx("test_acc")] = test_acc
    s[idx("gen_gap")] = test_loss - train_loss
    s[idx("grad_norm")] = grad_norm

    # Phase FSM last: wd_mult/phase_code reflect *this* step's metrics and gate
    # the *next* step's decay (production-equivalent 1-step lag).
    st.fsm.update(train_acc, test_acc, train_loss)
    s[WD_MULT_IDX] = st.fsm.wd_mult
    s[PHASE_CODE_IDX] = st.fsm.phase_code


# <<< source
