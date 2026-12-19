import platform
import re
import subprocess
from pathlib import Path

import pytest

from cgeval.adapters import env

_REPO = Path(env.__file__).resolve().parent


def _head() -> str:
    done = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=_REPO, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


@pytest.mark.skipif(
    not any((d / ".git").exists() for d in _REPO.parents), reason="needs a git checkout"
)
def test_the_commit_is_cgevals_own_whatever_the_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.chdir(tmp_path)
    commit = env.git_commit()
    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", commit), commit
    assert commit.removesuffix("-dirty") == _head()


def test_off_git_the_commit_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_git(*_args: str) -> str:
        raise FileNotFoundError("git")

    monkeypatch.setattr(env, "_git", _no_git)
    assert env.git_commit() == "unknown"


def test_a_host_without_proc_cpuinfo_names_its_cpu_from_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _absent(_self: Path) -> bool:
        return False

    monkeypatch.setattr(Path, "is_file", _absent)
    monkeypatch.setattr(platform, "processor", lambda: "")
    assert env._cpu_model() == "unknown"
    monkeypatch.setattr(platform, "processor", lambda: "arm64")
    assert env._cpu_model() == "arm64"
