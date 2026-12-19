"""The GitHub repository settings a public repo needs, read through `gh` after the visibility flip."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from publish_check_rules.context import Context
from publish_check_rules.model import Check, Hit, PublishCheckError, Scan

__all__ = ["checks", "has_admin_rights", "ruleset_protection", "settings_problems"]

_GH_TIMEOUT_S = 60
_REMOTE = re.compile(r"github\.com[:/](?P<slug>[^/\s]+/[^/\s]+?)(?:\.git)?$")
_NOT_FOUND = "HTTP 404"


def settings_problems(repo: dict[str, object], protection: dict[str, object] | None) -> list[str]:
    """What is missing from a public repository's settings."""
    security = repo.get("security_and_analysis")
    scanning = security.get("secret_scanning") if isinstance(security, dict) else None
    push = security.get("secret_scanning_push_protection") if isinstance(security, dict) else None
    checks = [
        (bool(repo.get("description")), "no description"),
        (bool(repo.get("topics")), "no topics"),
        (not repo.get("has_wiki"), "wiki is on"),
        (not repo.get("has_projects"), "projects are on"),
        (_enabled(scanning), "secret scanning is off"),
        (_enabled(push), "push protection is off"),
        (protection is not None, "main has no branch protection"),
        (protection is None or _required_checks(protection), "main does not require CI"),
        (protection is None or not _allows_force(protection), "main allows force pushes"),
    ]
    return [problem for ok, problem in checks if not ok]


def has_admin_rights(repo: dict[str, object]) -> bool:
    """Whether the token behind `gh` may read branch protection and the security settings.

    The Actions `GITHUB_TOKEN` never can, so CI skips this audit and a maintainer runs it locally.
    """
    permissions = repo.get("permissions")
    return isinstance(permissions, dict) and permissions.get("admin") is True


def _enabled(feature: object) -> bool:
    return isinstance(feature, dict) and feature.get("status") == "enabled"


def _required_checks(protection: dict[str, object]) -> bool:
    status = protection.get("required_status_checks")
    return isinstance(status, dict) and bool(status.get("contexts") or status.get("checks"))


def _allows_force(protection: dict[str, object]) -> bool:
    force = protection.get("allow_force_pushes")
    return isinstance(force, dict) and bool(force.get("enabled"))


def _run_gh(root: Path, endpoint: str) -> object | None:
    """The parsed JSON of one `gh api` call; None when the endpoint answers 404."""
    try:
        done = subprocess.run(
            ["gh", "api", endpoint],
            capture_output=True,
            text=True,
            check=False,
            timeout=_GH_TIMEOUT_S,
            cwd=root,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PublishCheckError(f"gh could not run: {exc}") from exc
    if done.returncode != 0 and _NOT_FOUND in done.stderr:
        return None
    if done.returncode != 0:
        raise PublishCheckError(f"gh api {endpoint} failed: {done.stderr.strip()[:300]}")
    payload: object = json.loads(done.stdout)
    return payload


def _gh(root: Path, endpoint: str) -> dict[str, object] | None:
    payload = _run_gh(root, endpoint)
    if payload is not None and not isinstance(payload, dict):
        raise PublishCheckError(
            f"gh api {endpoint} returned {type(payload).__name__}, not an object"
        )
    return payload


def _gh_rules(root: Path, endpoint: str) -> list[dict[str, object]]:
    payload = _run_gh(root, endpoint)
    if payload is None:
        return []
    if not isinstance(payload, list) or not all(isinstance(rule, dict) for rule in payload):
        raise PublishCheckError(f"gh api {endpoint} did not return a list of rules")
    return payload


def ruleset_protection(rules: list[dict[str, object]]) -> dict[str, object] | None:
    """The active branch rules, in the shape of classic branch protection; None without rules."""
    if not rules:
        return None
    required: list[object] = []
    for rule in rules:
        params = rule.get("parameters")
        if rule.get("type") == "required_status_checks" and isinstance(params, dict):
            found = params.get("required_status_checks")
            required = found if isinstance(found, list) else []
    blocks_force = any(rule.get("type") == "non_fast_forward" for rule in rules)
    return {
        "required_status_checks": {"checks": required},
        "allow_force_pushes": {"enabled": not blocks_force},
    }


def _slug(root: Path) -> str | None:
    done = subprocess.run(
        ["git", "-C", str(root), "remote", "get-url", "origin"],
        capture_output=True,
        text=True,
        check=False,
    )
    match = _REMOTE.search(done.stdout.strip())
    return match["slug"] if match else None


def scan_settings(ctx: Context) -> Scan:
    if shutil.which("gh") is None or not ctx.external:
        return Scan(0, note="gh not installed or external tools disabled; settings not read")
    slug = _slug(ctx.root)
    if slug is None:
        return Scan(0, note="no GitHub origin remote; settings are checked after the move")
    repo = _gh(ctx.root, f"repos/{slug}")
    if repo is None or repo.get("private"):
        return Scan(0, note=f"{slug} is not public yet; settings are checked after the flip")
    if not has_admin_rights(repo):
        return Scan(
            0,
            note=f"token has no admin rights on {slug}; run `make publish-check` locally to audit settings",
        )
    branch = str(repo.get("default_branch", "main"))
    protection = _gh(ctx.root, f"repos/{slug}/branches/{branch}/protection")
    if protection is None:
        protection = ruleset_protection(
            _gh_rules(ctx.root, f"repos/{slug}/rules/branches/{branch}")
        )
    hits = tuple(Hit(slug, 0, "CFG-SETTINGS", p) for p in settings_problems(repo, protection))
    return Scan(1, hits, note="gh api ran")


def checks() -> tuple[Check, ...]:
    return (
        Check("CFG-SETTINGS", "config", "GitHub settings of the public repository", scan_settings),
    )
