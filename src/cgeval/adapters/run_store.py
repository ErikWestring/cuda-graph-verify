"""RunStore: where one run writes its files, each by atomic rename."""

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from cgeval.core.errors import ResultsSchemaError
from cgeval.core.results_schema import ResultsV2
from cgeval.core.verdicts import StageVerdict

__all__ = ["RunStore", "read_results"]

_VERDICTS = TypeAdapter(tuple[StageVerdict, ...])


class RunStore:
    """One directory per run; ``results.json`` and ``report.md`` land via write-then-rename."""

    def __init__(self, run_dir: Path) -> None:
        """Create ``run_dir`` if needed."""
        run_dir.mkdir(parents=True, exist_ok=True)
        self._dir = run_dir

    def write_text(self, name: str, text: str) -> Path:
        """Write one file of the run by write-then-rename, so no reader sees it half done."""
        target = self._dir / name
        fd, tmp = tempfile.mkstemp(dir=self._dir, prefix=f".{name}.")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
            Path(tmp).replace(target)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return target

    def write_results(self, results: ResultsV2, markdown: str) -> tuple[Path, Path]:
        """Write ``results.json``, ``report.md`` and, when measured, ``env.json``."""
        json_path = self.write_text("results.json", results.model_dump_json(indent=2))
        if results.env is not None:
            self.write_text("env.json", results.env.model_dump_json(indent=2))
        return json_path, self.write_text("report.md", markdown)

    def write_verdicts(self, verdicts: Sequence[StageVerdict]) -> Path:
        """Write ``verdicts.json``: every verdict so far, so a run that dies mid-way keeps them."""
        return self.write_text(
            "verdicts.json", _VERDICTS.dump_json(tuple(verdicts), indent=2).decode("utf-8")
        )


def read_results(run_dir: Path) -> ResultsV2:
    """Load ``results.json``; a missing file or a schema mismatch is a ``ResultsSchemaError``."""
    path = run_dir / "results.json"
    try:
        return ResultsV2.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as err:
        raise ResultsSchemaError(f"{path} is not a readable ResultsV2 file: {err}") from err
