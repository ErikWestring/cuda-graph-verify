"""Verbatim excerpt of the reference trainer's ``src/grokking/scaled/number_fourier.py``.

The source's Fourier readout: the share of non-DC DFT power the top ``TOP_K`` frequencies of the
embedding rows carry. Never edit below the first marker; ``tests/contract/test_source_excerpts.py``
pins the code lines.
"""

from __future__ import annotations

import torch


# >>> source src/grokking/scaled/number_fourier.py:17-17 @1db9f078
TOP_K = 5  # pre-stated: key-frequency count of the canonical mod-113 models
# <<< source

# >>> source src/grokking/scaled/number_fourier.py:30-35 @1db9f078
@torch.no_grad()
def number_fourier_topk_frac(embedding: torch.Tensor, number_tokens: torch.Tensor) -> float:
    """Top-TOP_K share of non-DC Fourier power of embedding[number_tokens] along the number axis."""
    rows = embedding[number_tokens.to(embedding.device)].float()
    power = torch.fft.rfft(rows, dim=0).abs().square().sum(dim=1)[1:]
    return float(power.topk(TOP_K).values.sum() / power.sum())
# <<< source
