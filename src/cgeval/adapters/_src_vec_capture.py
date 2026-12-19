"""Vectorized trainer state and graph capture, pasted verbatim from the reference trainer.

``VecState``, ``build_vec_state``, the in-graph FFT recorder, ``_warmup_and_restore`` and
``capture_graphs`` of ``runtimes/cudagraph/vectorized.py``. Never edit below the first marker;
``tests/contract/test_source_excerpts.py`` pins the code lines. The source's replay loop, file writers
and spectral trackers are not pasted: ``VecGraphs`` replays the two graphs on the same cadence and
``AsyncWindowWriter`` carries the rows out.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch.func import stack_module_state

from cgeval.adapters._src_capture import (
    validate_config_for_cudagraph,
)
from cgeval.adapters._src_train_loop import setup_determinism
from cgeval.adapters.source_config import ExperimentConfig
from cgeval.core._src_data import make_dataset
from cgeval.core._src_model import make_model
from cgeval.core._src_vectorized import (
    FIELD_NAMES,
    BatchedFSM,
    _adamw_step,
    _batched_eval_fn,
    _batched_grad_fn,
    _BatchedFn,
    _record_grad_metrics,
    _record_weight_metrics,
    _select_forward,
)


# >>> source src/grokking/runtimes/cudagraph/vectorized.py:76-80 @1db9f078
_WARMUP_STEPS = 5
_FLUSH_EVERY = 10_000  # sync + write buffered GPU metric rows to disk
# Cadence (in metric steps) at which the full per-neuron spectrum is retained for
# fft_spectrum.npz and the W_in grad snapshot for eager effective-rank SVD.
_SPECTRUM_THIN = 10
# <<< source

# >>> source src/grokking/runtimes/cudagraph/vectorized.py:255-458 @1db9f078
@dataclass
class VecState:
    """All mutable training state; tensors at fixed GPU addresses after alloc.

    All tensors here are captured into the CUDA graph's private pool and must
    stay at the same addresses for the process lifetime.  The AdamW
    hyperparameter fields (``beta1``, ``beta2``, ``eps``, ``lr``, ``wd_base``)
    are 0-dim CUDA tensors rather than Python floats so the captured graph
    performs the exponentiation (``beta ** step_t``) on-GPU without baking the
    host-side scalar as a constant node per replay.
    """

    params: dict[str, torch.Tensor]  # {name: Tensor[N, *shape]}
    buffers: dict[str, torch.Tensor]
    base_model: torch.nn.Module
    m: dict[str, torch.Tensor]  # AdamW first moment  [N, *shape]
    v: dict[str, torch.Tensor]  # AdamW second moment [N, *shape]
    mem_grad: dict[str, torch.Tensor]  # grads latched at MEMORIZED rising edge [N, *shape]
    step_t: torch.Tensor  # 0-dim — advances inside graph
    fsm: BatchedFSM
    train_x: torch.Tensor
    train_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    n_seeds: int
    modulus: int
    # 0-dim CUDA tensors for the AdamW hyperparameters consumed inside the graph,
    # so the captured step has no Python→CUDA scalar conversions (which would
    # otherwise be baked as host-side constant nodes per replay).
    beta1: torch.Tensor = field(init=False)
    beta2: torch.Tensor = field(init=False)
    eps: torch.Tensor = field(init=False)
    lr: torch.Tensor = field(init=False)
    wd_base: torch.Tensor = field(init=False)
    # GPU metric buffers — written inside the full graph / replay loop only.
    static_row: torch.Tensor = field(init=False)  # [N, n_fields]
    metrics_storage: torch.Tensor = field(init=False)  # [n_rows, N, n_fields]
    # W_in grad snapshot for eager (off-graph) effective-rank SVD: the current
    # full-graph step's W_in grad is async-copied into a slot of this pinned ring
    # buffer at the spectrum-thinning cadence; SVD runs in a batch at flush.
    erank_host: torch.Tensor = field(init=False)  # [frames_per_window, N, d_model, d_mlp] pinned CPU
    # Stable-address reference to the full graph's W_in grad buffer, set after
    # capture; the replay loop async-copies it to erank_host on thinned frames
    # only (no per-step in-graph copy).
    grad_W_in_ref: torch.Tensor | None = field(init=False, default=None)
    # FFT buffers. dft_re/dft_im are the rfft-equivalent DFT matrices (graph-safe
    # matmul; cuFFT is not capturable). fft_flat holds the current full-graph
    # step's per-seed power spectrum (the only GPU FFT buffer). At each
    # sparse_fft_every step the replay loop async-copies fft_flat into a slot of
    # fft_host — a CPU *pinned* ring buffer sized to one flush window — so the
    # per-run spectrum is never resident on the GPU (keeping the caching allocator
    # off the graph pool) and the copy stays async (no extra sync).
    dft_re: torch.Tensor = field(init=False)  # [modulus, n_freqs]
    dft_im: torch.Tensor = field(init=False)  # [modulus, n_freqs]
    fft_flat: torch.Tensor = field(init=False)  # [N, d_mlp, n_freqs] (GPU)
    fft_host: torch.Tensor = field(init=False)  # [frames_per_window, N, d_mlp, n_freqs] pinned CPU


def build_vec_state(cfg: ExperimentConfig, n_seeds: int, device: str, seeds: list[int] | None = None) -> VecState:
    """Initialize N seed models and build batched training state.

    Each model is initialized with its actual seed value (not its slot index)
    so results are bit-identical to the single-seed runtime for every seed k —
    passing ``range(n_seeds)`` would initialize slot k with seed=k, which agrees
    only when seeds are 0-based consecutive.

    ``use_attn_result`` and ``use_hook_mlp_in`` are stripped for the same reason
    as in ``build_state``: the hand-rolled ``fwd_last_pos`` / ``fwd_multilayer``
    never materialise per-head hook tensors, so honoring those flags would cost
    ~2.5× with no benefit.

    Args:
        cfg: Experiment configuration.
        n_seeds: Number of seeds to train in parallel.
        device: CUDA device string.
        seeds: Explicit seed list (defaults to range(n_seeds) if None).

    Returns:
        VecState with stacked model parameters and optimizer state for N seeds.
    """
    # fwd_last_pos hand-rolls exactly this architecture — fail loudly otherwise
    # (the config-drop lesson, docs/cudagraph.md §3: never silently ignore keys).
    m = cfg.model
    # fwd_last_pos (1-layer) / fwd_multilayer (>1) hand-roll the no-LN ReLU
    # architecture at any depth; LayerNorm is the cudagraph_vectorized_ln variant's
    # job. Fail loudly on anything else (the config-drop lesson, §3 / §12).
    if (m.act_fn, m.normalization_type) != ("relu", "none") or m.n_layers < 1:
        raise ValueError(
            "vectorized trainer supports only the canonical no-LN ReLU model "
            f"(n_layers≥1, act_fn=relu, normalization_type=none); got "
            f"n_layers={m.n_layers}, act_fn={m.act_fn}, normalization_type={m.normalization_type}"
        )
    validate_config_for_cudagraph(cfg, allow_multilayer=True)
    # Per-seed init must use the *actual* seed values (cfg.seeds), not the 0-based
    # slot index — otherwise seed_K's weights are init'd with seed=index, diverging
    # from the single-seed runtime (which uses make_model(seed=K)). Defaults to
    # range(n_seeds) only when no explicit seed list is supplied.
    seed_list = list(seeds) if seeds is not None else list(range(n_seeds))
    if len(seed_list) != n_seeds:
        raise ValueError(f"seeds has {len(seed_list)} entries but n_seeds={n_seeds}")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError(
            f"duplicate seeds in {seed_list}: each slot must be an independent draw "
            "(per-seed output dirs are slot-indexed, so a repeated seed silently "
            "produces correlated 'samples')"
        )
    setup_determinism(seed_list[0], cfg.training)
    train_ds, test_ds = make_dataset(cfg.task)

    model_cfg = cfg.model.model_copy(update={"use_attn_result": False, "use_hook_mlp_in": False})
    models = []
    for s in seed_list:
        setup_determinism(s, cfg.training)
        models.append(
            make_model(
                model_cfg,
                cfg.task,
                seed=s,
                device=device,
                compile=False,
                compile_mode=cfg.training.compile_mode,
            )
        )

    params, buffers = stack_module_state(models)
    spike = cfg.schedule.wd_spike

    fsm = BatchedFSM(
        cfg.transitions,
        n_seeds=n_seeds,
        device=device,
        wd_boost=spike.multiplier if spike.enabled else 1.0,
        extra_steps=spike.end_phase_extra_steps if spike.enabled else 0,
    )
    vst = VecState(
        params=params,
        buffers=buffers,
        base_model=models[0],
        m={k: torch.zeros_like(v) for k, v in params.items()},
        v={k: torch.zeros_like(v) for k, v in params.items()},
        mem_grad={k: torch.zeros_like(v) for k, v in params.items()},
        step_t=torch.tensor(0.0, device=device),
        fsm=fsm,
        train_x=train_ds.inputs.to(device),
        train_y=train_ds.labels.to(device),
        test_x=test_ds.inputs.to(device),
        test_y=test_ds.labels.to(device),
        n_seeds=n_seeds,
        modulus=cfg.task.modulus,
    )
    o = cfg.optimizer
    vst.beta1 = torch.tensor(float(o.beta1), device=device)
    vst.beta2 = torch.tensor(float(o.beta2), device=device)
    vst.eps = torch.tensor(float(o.eps), device=device)
    vst.lr = torch.tensor(float(o.lr), device=device)
    vst.wd_base = torch.tensor(float(o.weight_decay), device=device)

    vst.static_row = torch.zeros(n_seeds, len(FIELD_NAMES), device=device)
    n_rows = cfg.training.total_steps // cfg.logging.metrics_every + 2
    vst.metrics_storage = torch.zeros(n_rows, n_seeds, len(FIELD_NAMES), device=device)

    # FFT setup. rfft over the `modulus` token activations → n_freqs = p//2 + 1.
    # |rfft(x)|^2 = (x @ Re)^2 + (x @ Im)^2 with the same norm=None convention as
    # np.fft.rfft / neuron_fourier_spectrum, so the spectra are bit-comparable to
    # the single-seed path. W_E[:p] drops the '=' token (d_vocab = p + 1).
    p = cfg.task.modulus
    d_mlp = vst.params["blocks.0.mlp.W_in"].shape[-1]
    n_freqs = p // 2 + 1
    k = torch.arange(p, device=device, dtype=torch.float32).unsqueeze(1)  # [p, 1]
    f = torch.arange(n_freqs, device=device, dtype=torch.float32).unsqueeze(0)  # [1, F]
    ang = 2.0 * torch.pi * k * f / p  # [p, F]
    vst.dft_re = torch.cos(ang)
    vst.dft_im = -torch.sin(ang)
    vst.fft_flat = torch.zeros(n_seeds, d_mlp, n_freqs, device=device)
    # Pinned host ring buffer holding at most one flush window of FFT frames.
    # float16 (spectra are cast to float16 for the spectrum blob anyway, and the
    # frequency-state derivation upcasts back to float32) — halves the pinned
    # footprint vs float32.
    frames_per_window = _FLUSH_EVERY // cfg.logging.sparse_fft_every + 2
    vst.fft_host = torch.zeros(frames_per_window, n_seeds, d_mlp, n_freqs, dtype=torch.float16, pin_memory=True)

    # Eager effective-rank: snapshot W_in grad on a much sparser cadence (every
    # _SPECTRUM_THIN-th FFT frame) so the SVD-input pinned buffer stays small.
    d_model = vst.params["blocks.0.mlp.W_in"].shape[-2]
    erank_frames = frames_per_window // _SPECTRUM_THIN + 2
    vst.erank_host = torch.zeros(erank_frames, n_seeds, d_model, d_mlp, dtype=torch.float16, pin_memory=True)

    # Buffer-size floors the replay loop relies on but never re-checks: a metrics
    # row is appended every metrics_every steps (plus one forced final row), and a
    # full flush window holds at most _FLUSH_EVERY/sparse_fft_every FFT frames. A
    # clear AssertionError here beats a silent out-of-bounds index / dropped frame.
    total = cfg.training.total_steps
    metrics_every = cfg.logging.metrics_every
    max_metrics_rows = -(-total // metrics_every) + 1  # ceil(total/metrics_every) + forced final
    assert vst.metrics_storage.shape[0] >= max_metrics_rows, (
        f"metrics_storage has {vst.metrics_storage.shape[0]} rows but the replay can write "
        f"up to {max_metrics_rows} (ceil(total_steps/metrics_every)+1)"
    )
    max_window_frames = -(-_FLUSH_EVERY // cfg.logging.sparse_fft_every)  # ceil per flush window
    assert vst.fft_host.shape[0] >= max_window_frames, (
        f"fft_host holds {vst.fft_host.shape[0]} frames but a flush window can write up to "
        f"{max_window_frames} (ceil(_FLUSH_EVERY/sparse_fft_every))"
    )
    return vst
# <<< source

# >>> source src/grokking/runtimes/cudagraph/vectorized.py:866-885 @1db9f078
def _record_fft(vst: VecState) -> None:
    """Compute per-seed power spectra via DFT matmuls and record to fft_flat.

    Uses the layer-0 shortcut ``W_E[:p] @ W_in`` (exact for a 1-layer model
    where each MLP neuron's pre-activation is linear in the embedding); this
    shortcut is *wrong* for layer > 0 (see docs/cudagraph.md §12.2).
    ``W_E[:p]`` excludes the ``=`` token at index ``p`` (vocabulary size is
    ``p + 1``).  DFT matrices replace ``torch.fft.rfft`` because cuFFT is
    not capturable in a CUDA graph.

    Args:
        vst: Vectorized training state (fft_flat filled in-place).
    """
    p = vst.dft_re.shape[0]
    w_e = vst.params["embed.W_E"][:, :p]  # [N, p, d_model]
    w_in = vst.params["blocks.0.mlp.W_in"]  # [N, d_model, d_mlp]
    tok = torch.bmm(w_e, w_in).transpose(1, 2)  # [N, d_mlp, p]
    re = tok @ vst.dft_re  # [N, d_mlp, F]
    im = tok @ vst.dft_im
    vst.fft_flat.copy_(re * re + im * im)
# <<< source

# >>> source src/grokking/runtimes/cudagraph/vectorized.py:888-996 @1db9f078
def _warmup_and_restore(
    vst: VecState, batched_grad: _BatchedFn, batched_eval: _BatchedFn, cfg: ExperimentConfig
) -> None:
    """Warm all kernels with real steps and restore clean initial state.

    Unlike the single-seed warmup (which uses ``torch.optim.AdamW.step()``),
    this function runs a plain SGD warmup (``param -= lr * grad``) because the
    manual AdamW tensors (``m``, ``v``, ``step_t``) are initialized to zero and
    are zeroed again on restore — the warmup only needs to materialise kernel
    caches, not to prime optimizer state.

    The restore copies params back to the same tensor addresses (``copy_``,
    not rebinding), zeros all moments and ``step_t``, and calls ``fsm.reset()``
    so the captured graph starts from a clean step-0 state.

    Args:
        vst: Vectorized training state (params restored in-place).
        batched_grad: Vmapped gradient function.
        batched_eval: Vmapped evaluation function.
        cfg: Experiment configuration.
    """
    saved = {k: v.clone() for k, v in vst.params.items()}
    lr = cfg.optimizer.lr
    grads: dict[str, torch.Tensor] = {}
    for _ in range(_WARMUP_STEPS):
        grads, _ = batched_grad(vst.params, vst.train_x, vst.train_y)
        with torch.no_grad():
            for name in vst.params:
                vst.params[name].sub_(grads[name] * lr)
    with torch.no_grad():  # warm the test-shape, weight-metric, grad-geometry and FFT kernels
        batched_eval(vst.params, vst.test_x, vst.test_y)
        _record_weight_metrics(vst)
        _record_grad_metrics(vst, grads)
        _record_fft(vst)
    torch.cuda.synchronize()
    for k in vst.params:
        vst.params[k].data.copy_(saved[k])
    for k in vst.m:
        vst.m[k].zero_()
        vst.v[k].zero_()
        vst.mem_grad[k].zero_()
    vst.step_t.zero_()
    vst.fsm.reset()
    torch.cuda.synchronize()


# ── Graph capture ──────────────────────────────────────────────────────────────


def capture_graphs(vst: VecState, cfg: ExperimentConfig) -> tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph | None]:
    """Capture full and light (optional) CUDA graphs for N-seed training.

    The full graph captures: tick → vmapped grad → AdamW → test eval → FSM update
    → per-seed row write → weight metrics → grad metrics → FFT.
    The light graph captures (sharing the full graph's pool): tick → vmapped grad →
    AdamW only.  Both graphs share the same parameter/moment/FSM tensors, so they
    advance the same model — the only difference is whether metrics are recorded.

    ``vst.grad_W_in_ref`` is set to the ``W_in`` gradient buffer's address after
    full-graph capture; the replay loop reads it directly (no in-graph copy) for
    the effective-rank SVD.  ``detach()`` drops autograd metadata from the vmap
    output so the CPU copy does not carry grad-requiring tensors.

    Args:
        vst: Vectorized training state.
        cfg: Experiment configuration.

    Returns:
        Tuple of (full_graph, light_graph) where light_graph is None if metrics_every <= 1.
    """
    forward = _select_forward(cfg.model.n_layers)
    batched_grad = _batched_grad_fn(forward)
    batched_eval = _batched_eval_fn(forward)
    _warmup_and_restore(vst, batched_grad, batched_eval, cfg)

    g_full = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_full):
        vst.fsm.tick()
        grads, (train_losses, train_accs) = batched_grad(vst.params, vst.train_x, vst.train_y)
        with torch.no_grad():
            _adamw_step(vst, grads)
            te_losses, te_accs = batched_eval(vst.params, vst.test_x, vst.test_y)
            vst.fsm.update(train_accs, te_accs, train_losses)
            row = vst.static_row
            row[:, 0].copy_(train_losses)
            row[:, 1].copy_(train_accs)
            row[:, 2].copy_(te_losses)
            row[:, 3].copy_(te_accs)
            row[:, 4].copy_(vst.fsm.phase_code)
            row[:, 5].copy_(vst.fsm.wd_mult)
            _record_weight_metrics(vst)
            _record_grad_metrics(vst, grads)
            _record_fft(vst)
    # The W_in grad buffer lives at a fixed address in the graph pool; the replay
    # loop reads it after a full replay (no per-step copy in the captured graph).
    # detach() drops the autograd tracking the vmap'd grad output carries (same
    # address; the replay-loop copy must not pull a grad-requiring tensor to CPU).
    vst.grad_W_in_ref = grads["blocks.0.mlp.W_in"].detach()

    if cfg.logging.metrics_every <= 1:
        return g_full, None

    g_light = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_light, pool=g_full.pool()):
        vst.fsm.tick()
        grads, _ = batched_grad(vst.params, vst.train_x, vst.train_y)
        with torch.no_grad():
            _adamw_step(vst, grads)
    return g_full, g_light
# <<< source
