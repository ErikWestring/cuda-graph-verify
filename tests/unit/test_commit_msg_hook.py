import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from check_commit_msg import violations


def test_clean_conventional_message_passes() -> None:
    assert violations("feat(config): load TOML run configs\n\nWhy the loader exists.\n") == []


def test_non_conventional_and_long_subjects_fail() -> None:
    assert violations("updated stuff\n")
    assert violations("feat: " + "x" * 80 + "\n")


def test_ids_trailers_and_copyright_fail() -> None:
    assert violations("fix(s1): repair onsets [TASK-12]\n")
    assert violations("fix(s1): repair onsets\n\nCo-Authored-By: someone\n")
    assert violations("fix(s1): repair onsets\n\nCopyright: someone\n")


def test_comment_lines_are_ignored() -> None:
    assert violations("fix(s1): repair onsets\n# TASK-12 in the template\n") == []
