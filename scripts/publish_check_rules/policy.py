"""Rule data: paths, sizes, required config entries and scopes."""

from __future__ import annotations

MAX_FILE_BYTES = 500_000
MEDIUM_FILE_BYTES = 100_000

# (rule id, summary, regex searched in the repo-relative path)
DENY_PATHS: tuple[tuple[str, str, str], ...] = (
    ("PATH-CLAUDE-DIR", "agent working directory", r"(^|/)\.(claude|opencode)/"),
    ("PATH-CLAUDE-MD", "agent instruction file", r"(^|/)CLAUDE[^/]*\.md$"),
    ("PATH-AGENTS-MD", "agent instruction file", r"(^|/)AGENTS\.md$"),
    ("PATH-SESSION", "session notes", r"(^|/)\.?SESSION"),
    ("PATH-FILES-TOO-LONG", "gate scratch file", r"files_too_long"),
    ("PATH-DIGEST", "generated digest", r"_digest\.md$"),
    ("PATH-DOCS-PRIVATE", "private docs directory", r"^docs/(index|plans|quality|results)/"),
    ("PATH-MUTANTS", "mutation output", r"^mutants/"),
    (
        "PATH-REVIEWS",
        "review, report or research document",
        r"^docs/(reviews|reports|research)/|opencode_comments",
    ),
    ("PATH-LOG-LOCK", "log or lock file", r"\.log$|(?<![^/])(?!uv\.lock$)[^/]*\.lock$"),
    ("PATH-WEIGHTS", "model weights", r"\.(safetensors|bin|pt|pth|gguf|ckpt|onnx|h5)$"),
    ("PATH-ENV", "environment file", r"(^|/)\.env(?!\.example$)(\.[^/]*)?$"),
    (
        "PATH-CACHE",
        "cache or editor directory",
        r"^cache/|(^|/)(__pycache__|\.venv|\.pytest_cache|\.ruff_cache|\.hypothesis|\.mypy_cache"
        r"|node_modules|\.idea|\.vscode)/|\.pyc$|(^|/)\.DS_Store$",
    ),
)

SELF_EXEMPT = (
    "scripts/publish_check.py",
    "scripts/publish_check_rules/*",
    "scripts/publish_check_allow.toml",
)
NAME_ALLOWED_FILES = ("LICENSE", "LICENSE.*", "CITATION.cff", "pyproject.toml")

# Markdown pages under ORPHAN_SCOPE must be reachable by links from the README. Issue and pull
# request templates are form bodies, so DOCS-HEADINGS does not ask them for a title.
ORPHAN_SCOPE = ("docs/*",)
HEADING_EXEMPT = (".github/*",)

DOC_SCOPE = ("README.md", "CONTRIBUTING.md", "CHANGELOG.md", "docs/*")
CLAIM_SCOPE = ("README.md", "results/*/report.md")
PRD_SCOPE = ("docs/prd/*",)
CODE_SCOPE = ("src/*", "tests/*", "configs/*", "Makefile", "pyproject.toml", ".github/*")
TOOL_SCOPE = ("Makefile", ".github/*", "pyproject.toml", ".pre-commit-config.yaml")
FORBIDDEN_TOOLS = ("mutmut", "mutation", "cosmic-ray", "scrutiny")
CHANGELOG_HEADER = r"^#{1,6}\s"

REQUIRED_GITIGNORE = (
    ".claude/",
    "CLAUDE.md",
    "SESSION_LOG.md",
    ".SESSION.md",
    "files_too_long.md*",
    "_digest.md",
    "docs/index/",
    "docs/plans/",
    ".hypothesis/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".grimp_cache/",
    ".import_linter_cache/",
    ".coverage*",
    "htmlcov/",
    "coverage.xml",
    "mutants/",
    ".benchmarks/",
    "*.log",
    "cache/",
    ".venv/",
)
UV_LOCK_EXEMPTION = "!uv.lock"

RUFF_REQUIRED = (
    "E",
    "F",
    "W",
    "I",
    "B",
    "UP",
    "SIM",
    "RUF",
    "PT",
    "S",
    "T20",
    "PGH",
    "PL",
    "ERA",
)

RESULT_FILES = ("report.md", "results.json", "env.json")  # what RunStore.write_results writes
RESULT_STRING_MAX_CHARS = 200
LONG_STRING_FILES = ("results/*.json", "tests/parity/fixtures.json")

# Repository front door (REPO-*). GitHub finds community files at the root, in docs/ or .github/.
_COMMUNITY_DIRS = ("", "docs/", ".github/")
LICENSE_FILES = ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING")
REQUIRED_FILES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("README", ("README.md", "README.rst")),
    ("licence", LICENSE_FILES),
    ("contributing guide", tuple(d + "CONTRIBUTING.md" for d in _COMMUNITY_DIRS)),
    ("security policy", tuple(d + "SECURITY.md" for d in _COMMUNITY_DIRS)),
    ("code of conduct", tuple(d + "CODE_OF_CONDUCT.md" for d in _COMMUNITY_DIRS)),
    ("changelog", ("CHANGELOG.md", "CHANGES.md", "HISTORY.md")),
)
# (SPDX id, phrases that all occur in the whitespace-normalised licence text), most specific first.
LICENSE_SIGNATURES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Apache-2.0", ("Apache License", "Version 2.0")),
    ("GPL-3.0-only", ("GNU GENERAL PUBLIC LICENSE", "Version 3")),
    ("AGPL-3.0-only", ("GNU AFFERO GENERAL PUBLIC LICENSE", "Version 3")),
    ("MPL-2.0", ("Mozilla Public License Version 2.0",)),
    ("BSD-3-Clause", ("Redistribution and use in source and binary forms", "Neither the name")),
    ("BSD-2-Clause", ("Redistribution and use in source and binary forms",)),
    ("MIT", ("Permission is hereby granted, free of charge",)),
    ("Unlicense", ("This is free and unencumbered software released into the public domain",)),
)
LICENSE_BADGE = r"img\.shields\.io/badge/licen[cs]e-([A-Za-z0-9.-]+?)-[a-z]+"
VERSION_SOURCES = ("src/*/__init__.py", "src/*/_version.py")
CITATION_KEYS = ("cff-version", "message", "title", "authors")
PROJECT_KEYS = (
    "name",
    "version",
    "description",
    "readme",
    "requires-python",
    "license",
    "authors",
    "keywords",
    "classifiers",
)
PROJECT_URL_LABELS = ("homepage", "repository", "source", "source code", "documentation")
DESCRIPTION_MIN_CHARS = 30
README_FRONT_LINES = 30
PITCH_MIN_CHARS = 40
README_START_SECTION = r"\b(?:install|installation|quick ?start|getting started|usage)\b"
# GitHub URL owners that are not repositories (actions marketplace, sponsors, ...).
GITHUB_NON_REPO = ("actions", "marketplace", "sponsors", "orgs", "settings", "features", "apps")
CHANGELOG_ENTRY = r"^\[?(?:Unreleased|v?\d+\.\d+(?:\.\d+)?[\w.+-]*)\]?(?:\s+-\s+\S.*)?$"
CHANGELOG_ENTRY_LEVEL = 2

SPELL_EXEMPT = ("uv.lock", "*.json", "*.jsonl", "*.csv", "*.svg")

# Optional LLM review (`publish_check.py llm`): which parts it reads and how each is described.
LLM_CHUNK_CHARS = 12_000
LLM_FRONT_LINES = 40
LLM_DOCSTRING_ITEMS = 40
LLM_DOC_INDEX = ("docs/README.md", "docs/index.md")
LLM_REPORT_GLOBS = ("results/*/report.md",)
LLM_SOURCE_GLOBS = ("src/*",)
LLM_SKIP_DOCS = ("README.md", "CHANGELOG.md", "LICENSE.md", "CODE_OF_CONDUCT.md")
LLM_ROLES = {
    "readme_front": "The first screen of the README: title, badges, pitch and teaser a visitor sees before scrolling.",
    "readme": "The rest of the README: usage, results, method summary and project information.",
    "doc_index": "The documentation index that routes readers to the right document.",
    "cli_help": "The command-line help text a user reads after installing.",
    "report": "A results report the tool generates; readers judge the numbers by it.",
    "docstrings": "Module, class and function docstrings sampled from the source code.",
    "metadata": "Package metadata shown on the package index and in search results.",
    "doc": "A documentation page linked from the README.",
}

# File hygiene (FMT-*, TREE-*): which files each rule skips, and what counts as normal.
FORMAT_EXEMPT = ("uv.lock", "*.svg", "*.patch", "*.diff")
CRLF_OK = ("*.bat", "*.cmd", "*.ps1")
MINIFIED_OK = ("*.json", "*.jsonl")
TAB_OK = ("Makefile", "*.mk", "*.tsv", "*.go", ".gitmodules")
EMPTY_OK = ("__init__.py", "py.typed", ".gitkeep")
FILENAME_OK = r"[A-Za-z0-9._/+@=-]+"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
PNG_TEXT_OK = ("Software", "Title", "Description")
JPEG_HEADER_BYTES = 65_536

REQUIRED_REFS_PREFIXES = ("refs/heads/main", "refs/tags/v")
HEX_SHA_LEN = 40
