"""bench --certified: a speedup is quoted only for trainers a certify run found green."""

import json
from pathlib import Path

import pytest

from cgeval.adapters.config import load_config
from cgeval.app.api import NANDA_SPEC
from cgeval.app.certificate import certified_digest, require_certified
from cgeval.core.errors import CgevalError
from cgeval.core.ports import BackendName

_ROOT = Path(__file__).parents[2]
_NANDA_CONFIG = _ROOT / "configs" / "nanda-113.toml"
_LANES = (BackendName("cudagraph"), BackendName("eager_gpu"))
_DIGEST = "abc"


def _write(path: Path, red: tuple[int, str] | None = None, skip: int | None = None) -> Path:
    verdicts: list[dict[str, object]] = [{"stage": 1, "backend": None, "verdict": "pass"}]
    for stage in (2, 3, 4):
        for lane in _LANES:
            verdict = "fail" if red == (stage, lane.value) else "pass"
            verdicts.append({"stage": stage, "backend": lane.value, "verdict": verdict})
    kept = [v for v in verdicts if v["stage"] != skip]
    path.write_text(json.dumps({"spec_digest": _DIGEST, "verdicts": kept}))
    return path


def test_green_run_certifies_both_trainers(tmp_path: Path) -> None:
    require_certified(_write(tmp_path / "results.json"), _LANES, _DIGEST)


@pytest.mark.parametrize("lane", ["cudagraph", "eager_gpu"])
def test_red_stage_is_named(tmp_path: Path, lane: str) -> None:
    results = _write(tmp_path / "results.json", red=(3, lane))
    with pytest.raises(CgevalError, match=rf"{lane}.*S3"):
        require_certified(results, _LANES, _DIGEST)


@pytest.mark.parametrize("stage", [1, 4])
def test_missing_stage_is_named(tmp_path: Path, stage: int) -> None:
    results = _write(tmp_path / "results.json", skip=stage)
    with pytest.raises(CgevalError, match=rf"no S{stage} verdict"):
        require_certified(results, _LANES, _DIGEST)


def test_other_spec_is_refused(tmp_path: Path) -> None:
    with pytest.raises(CgevalError, match="different spec"):
        require_certified(_write(tmp_path / "results.json"), _LANES, "other")


def test_a_shorter_certify_config_covers_the_same_training_step() -> None:
    expected = load_config(_NANDA_CONFIG).to_spec().digest()
    assert expected != NANDA_SPEC.digest()
    assert certified_digest(_NANDA_CONFIG, NANDA_SPEC) == expected
    assert certified_digest(None, NANDA_SPEC) == NANDA_SPEC.digest()


def test_a_config_for_another_model_is_refused(tmp_path: Path) -> None:
    smoke = _ROOT / "examples" / "custom_backend" / "smoke.toml"
    wider = tmp_path / "wider.toml"
    _ = wider.write_text(smoke.read_text().replace("d_model = 128", "d_model = 256"))
    with pytest.raises(CgevalError, match="different model"):
        certified_digest(wider, NANDA_SPEC)


@pytest.mark.parametrize("text", [None, "not json", '{"verdicts": 3}'])
def test_unreadable_results_are_refused(tmp_path: Path, text: str | None) -> None:
    results = tmp_path / "results.json"
    if text is not None:
        results.write_text(text)
    with pytest.raises(CgevalError, match=r"results\.json"):
        require_certified(results, _LANES, _DIGEST)
