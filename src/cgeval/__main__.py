"""``python -m cgeval``: the same entry point as the ``cgeval`` console script."""

import sys

from cgeval.cli.main import app

__all__: list[str] = []

if __name__ == "__main__":
    sys.exit(app())
