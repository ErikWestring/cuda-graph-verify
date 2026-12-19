# Contributing

Bug reports and small fixes are welcome. For anything larger, open an issue first so we can agree on
the shape of the change.

## Set up

```sh
uv sync --locked
./check.sh     # ruff, basedpyright, import-linter, pytest (CPU only)
```

`./check.sh` has to pass before a change is merged. CI runs the same command. GPU tests are marked
`gpu` and are skipped by default.

## Ground rules

- The code is layered `core` <- `adapters` <- `app` <- `cli`, and `import-linter` enforces it.
- Every function is typed. Errors are raised, not swallowed.
- New behaviour comes with a test. A bug fix comes with a test that fails without the fix.
- Files under `src/cgeval/**/_src_*.py` are verbatim excerpts of the trainer under test and are never
  reformatted or edited by hand.
- Commit messages are short plain sentences that say what changed and why.
