# Pinned source excerpts

The trainer code under test lives in a separate upstream repo. The harness never reimplements it. It pastes needed excerpts with identical code lines, so agreement between harness and source is evidence about the real trainer, not a copy matching itself.

- Each excerpt records the source commit and a content hash (the manifest). Code lines are identical to the pinned source. Comments and docstrings that carried local tracker ids were scrubbed for the public release. The hash covers the code lines only, without comments and docstrings. In this repo the hash check is an integrity check on the pasted files; the live source comparison runs only when `CGEVAL_SOURCE_REPO` is set.
- A pasted file is changed only by re-pasting it; harness code wraps the excerpts and never edits them.
- The manifest hash is checked on every run; the pinned-commit check runs only when the source repository is reachable (`CGEVAL_SOURCE_REPO`), and skips otherwise.
- The lane-coupling limits in `core/_src_leakage.py` (`total_param_norm` 1e-4, `grad_cos_sim` 1e-3) are upstream's and stay as pasted. Measured on the 4090, a seed trained in a batch against the same seed trained alone differs by at most 1.9e-6 over every metric in a 10-step run (`tests/unit/test_vectorized_backend.py`), at least 50x below the limits. Over 1000 steps `total_param_norm` differs by 0.15, far above the 1e-4 limit, and the check reports it as a warning (`results/nanda-113/verdicts.json`).
- Check: `CGEVAL_SOURCE_REPO=<path> uv run pytest -q tests/contract/test_source_excerpts.py`.
