import json
from pathlib import Path
from typing import cast

from cgeval.core.results_schema import ResultsV2

_SCHEMA = Path(__file__).resolve().parents[2] / "schemas" / "results.v2.json"


def test_the_committed_json_schema_matches_the_model() -> None:
    committed = cast(object, json.loads(_SCHEMA.read_text(encoding="utf-8")))
    assert committed == ResultsV2.model_json_schema()
