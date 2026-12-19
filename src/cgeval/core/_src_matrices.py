"""Verbatim excerpt of the reference trainer's ``src/grokking/runtimes/bedrock/matrices.py``.

The nine weight-matrix names the final-scalar drift verdict reads. Never edit below the first
marker; ``tests/contract/test_source_excerpts.py`` pins the code lines.
"""


# >>> source src/grokking/runtimes/bedrock/matrices.py:7-7 @1db9f078
MATRIX_NAMES: tuple[str, ...] = ("W_E", "W_pos", "W_Q", "W_K", "W_V", "W_O", "W_in", "W_out", "W_U")
# <<< source
