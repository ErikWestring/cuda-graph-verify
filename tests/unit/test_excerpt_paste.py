import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from cgeval.adapters.source_excerpts import (
    MANIFEST_NAME,
    ExcerptRange,
    load_manifest,
    paste_excerpt,
    read_region,
    sha256_code_lines,
    source_lines,
)
from cgeval.core.errors import ExcerptError

_SOURCE = "src/pkg/mod.py"
_TARGET = "src/cgeval/core/_src_mod.py"
_BODY = "".join(f"line_{i} = {i}\n" for i in range(1, 11))


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    return done.stdout.strip()


@pytest.fixture
def repos(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source"
    (source / "src/pkg").mkdir(parents=True)
    (source / _SOURCE).write_text(_BODY, encoding="utf-8")
    _git(source, "init", "-q")
    _git(source, "add", _SOURCE)
    _git(source, "commit", "-q", "-m", "init")
    commit = _git(source, "rev-parse", "HEAD")
    root = tmp_path / "root"
    (root / "src/cgeval/core").mkdir(parents=True)
    (root / _TARGET).write_text('"""Header."""\n', encoding="utf-8")
    (root / MANIFEST_NAME).write_text(f'commit = "{commit}"\nexcerpt = []\n', encoding="utf-8")
    # A later working-tree edit must not leak in: excerpts read the pinned commit.
    (source / _SOURCE).write_text("changed\n", encoding="utf-8")
    return source, root


def _wanted(first: int = 3, last: int = 5) -> ExcerptRange:
    return ExcerptRange(target=_TARGET, source=_SOURCE, first=first, last=last)


def _region(root: Path, wanted: ExcerptRange) -> list[str]:
    commit = load_manifest(root / MANIFEST_NAME).commit
    lines = (root / _TARGET).read_text(encoding="utf-8").splitlines(keepends=True)
    return read_region(lines, wanted.begin_marker(commit))


def test_paste_copies_the_lines_unchanged_and_records_their_hash(repos: tuple[Path, Path]) -> None:
    source, root = repos
    excerpt = paste_excerpt(source, root, _wanted())
    assert _region(root, _wanted()) == ["line_3 = 3\n", "line_4 = 4\n", "line_5 = 5\n"]
    assert load_manifest(root / MANIFEST_NAME).excerpt == (excerpt,)
    pinned = source_lines(source, load_manifest(root / MANIFEST_NAME).commit, _SOURCE)
    assert sha256_code_lines(pinned[2:5]) == excerpt.sha256


def test_a_one_byte_edit_changes_the_hash(repos: tuple[Path, Path]) -> None:
    source, root = repos
    excerpt = paste_excerpt(source, root, _wanted())
    target = root / _TARGET
    target.write_text(target.read_text(encoding="utf-8").replace("= 4", "= 5"), encoding="utf-8")
    assert sha256_code_lines(_region(root, _wanted())) != excerpt.sha256


def test_a_shifted_range_has_a_different_hash(repos: tuple[Path, Path]) -> None:
    source, root = repos
    excerpt = paste_excerpt(source, root, _wanted())
    pinned = source_lines(source, load_manifest(root / MANIFEST_NAME).commit, _SOURCE)
    assert sha256_code_lines(pinned[3:6]) != excerpt.sha256


def test_a_range_past_the_end_is_refused(repos: tuple[Path, Path]) -> None:
    source, root = repos
    with pytest.raises(ExcerptError, match="has 10 lines"):
        paste_excerpt(source, root, _wanted(9, 11))


def test_an_unknown_source_file_is_refused(repos: tuple[Path, Path]) -> None:
    source, root = repos
    with pytest.raises(ExcerptError, match="git show"):
        paste_excerpt(source, root, ExcerptRange(target=_TARGET, source="nope.py", first=1, last=1))


def test_a_region_without_its_end_marker_is_refused() -> None:
    begin = "# >>> source a.py:1-1 @00000000\n"
    with pytest.raises(ExcerptError, match="no end marker"):
        read_region([begin, "x = 1\n"], begin)


@pytest.mark.parametrize(
    ("target", "source", "first", "last"),
    [
        ("src/cgeval/core/fastmath.py", _SOURCE, 1, 1),
        (_TARGET, "../escape.py", 1, 1),
        (_TARGET, _SOURCE, 5, 4),
    ],
)
def test_bad_ranges_are_rejected(target: str, source: str, first: int, last: int) -> None:
    with pytest.raises(ValidationError):
        ExcerptRange(target=target, source=source, first=first, last=last)


def test_a_last_line_without_a_line_ending_is_refused(repos: tuple[Path, Path]) -> None:
    source, root = repos
    (source / _SOURCE).write_text("a = 1\nb = 2", encoding="utf-8")
    _git(source, "add", _SOURCE)
    _git(source, "commit", "-q", "-m", "no newline")
    commit = _git(source, "rev-parse", "HEAD")
    (root / MANIFEST_NAME).write_text(f'commit = "{commit}"\nexcerpt = []\n', encoding="utf-8")
    with pytest.raises(ExcerptError, match="no line ending"):
        paste_excerpt(source, root, _wanted(1, 2))
    paste_excerpt(source, root, _wanted(1, 1))


def test_a_manifest_that_is_not_toml_is_refused(tmp_path: Path) -> None:
    bad = tmp_path / MANIFEST_NAME
    bad.write_text("commit = = =\n", encoding="utf-8")
    with pytest.raises(ExcerptError, match=MANIFEST_NAME):
        _ = load_manifest(bad)


@pytest.mark.parametrize("copies", [0, 2])
def test_a_begin_marker_that_is_missing_or_repeated_is_refused(copies: int) -> None:
    begin = "# >>> source a.py:1-1 @00000000\n"
    with pytest.raises(ExcerptError, match=f"found {copies} times"):
        read_region([begin] * copies + ["x = 1\n"], begin)


_CODE = ["def f(x):\n", "    # note [ID-1]\n", "    return x + 1  # tail\n", "\n"]


def test_a_comment_only_change_keeps_the_code_hash() -> None:
    reworded = ["def f(x):\n", "    # a clearer note\n", "    return x + 1\n"]
    assert sha256_code_lines(reworded) == sha256_code_lines(_CODE)


def test_a_docstring_change_keeps_the_code_hash() -> None:
    documented = ["def f(x):\n", '    """Add one [ID-2]."""\n', "    return x + 1\n"]
    reworded = [
        "def f(x):\n",
        '    """Add one.\n',
        "\n",
        "    More.\n",
        '    """\n',
        "    return x + 1\n",
    ]
    assert sha256_code_lines(reworded) == sha256_code_lines(documented)
    assert sha256_code_lines(documented) == sha256_code_lines(["def f(x):\n", "    return x + 1\n"])


def test_a_string_statement_after_the_first_is_code_not_a_docstring() -> None:
    first = ["def f(x):\n", '    """doc"""\n', '    "keep"\n', "    return x\n"]
    second = ["def f(x):\n", '    """doc"""\n', '    "kept"\n', "    return x\n"]
    assert sha256_code_lines(first) != sha256_code_lines(second)


def test_a_code_change_breaks_the_code_hash() -> None:
    changed = [line.replace("x + 1", "x + 2") for line in _CODE]
    assert sha256_code_lines(changed) != sha256_code_lines(_CODE)


def test_a_hash_sign_inside_a_string_is_code() -> None:
    assert sha256_code_lines(['s = "# x"\n']) != sha256_code_lines(['s = "# y"\n'])


def test_lines_that_do_not_tokenize_are_refused() -> None:
    with pytest.raises(ExcerptError, match="do not tokenize"):
        sha256_code_lines(['s = """open\n'])


def test_lines_that_do_not_parse_as_python_are_refused() -> None:
    with pytest.raises(ExcerptError, match="do not parse"):
        _ = sha256_code_lines(["x = = 1\n"])
