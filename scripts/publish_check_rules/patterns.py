"""Rule data: regexes and word lists, kept in one place and written so they never match themselves."""

from __future__ import annotations

NOREPLY_SUFFIX = "@users.noreply.github.com"
# the committer GitHub records when a pull request is merged on the site
WEB_FLOW_COMMITTER = "noreply@github.com"

EMAIL = r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"

DATE_ISO = r"\b20[0-9]{2}-[01][0-9]-[0-3][0-9]\b"
DATE_MONTH = r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? (?:[0-3]?[0-9],? )?20[0-9]{2}\b"
TIMESTAMPS = (
    r"\b20[0-9]{2}-[01][0-9]-[0-3][0-9][T ][0-2][0-9]:[0-5][0-9]",
    r"(?<![\d:.])(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?![\d:])",
    r"(?<![\d.])1[5-9][0-9]{8}(?![\d.])",
)

HOME_UNIX = (r"/hom[e]/[A-Za-z0-9._-]+", r"/mn[t]/[a-z]/[Uu]sers?/", r"~/ai\b")
HOME_WINDOWS = (r"/Use[r]s/[A-Za-z0-9._-]+", r"[A-Za-z]:[\\/]+Use[r]s[\\/]")

PRIVATE_IP = (
    r"(?<![\d.])10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}(?![\d.])",
    r"(?<![\d.])192\.168\.[0-9]{1,3}\.[0-9]{1,3}(?![\d.])",
    r"(?<![\d.])172\.(?:1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}(?![\d.])",
    r"(?<![\d.])100\.(?:6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]{1,3}\.[0-9]{1,3}(?![\d.])",
    r"(?<![\d.])169\.254\.[0-9]{1,3}\.[0-9]{1,3}(?![\d.])",
)
PRIVATE_HOST = (
    r"(?<![A-Za-z0-9-])[a-z0-9][a-z0-9-]*\.(?:loca[l]|la[n]|interna[l]|hom[e]|cor[p]|intrane[t]|ts\.ne[t])\b",
    r"\bssh\s+[a-z_][a-z0-9_-]*@[a-z0-9.-]+",
)

GPU_UUID = r"\b(?:GPU|MIG)-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"

SECRET_PREFIXES = (
    r"\bgh[pousr]_[A-Za-z0-9]{36,}",
    r"\bgithub_pat_[A-Za-z0-9_]{22,}",
    r"\bglpat-[A-Za-z0-9_-]{20,}",
    r"\bsk-ant-[A-Za-z0-9_-]{20,}",
    r"\bsk-[A-Za-z0-9]{32,}",
    r"\bsk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{40,}",
    r"\bhf_[A-Za-z]{30,}",
    r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    r"\bAIza[0-9A-Za-z_-]{35}",
    r"\bnpm_[A-Za-z0-9]{36}",
    r"\bpypi-AgEIcHlwaS5vcmc[A-Za-z0-9_-]{20,}",
    r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----",
    r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.",
    r"://[^/\s:@]+:[^/\s@]{3,}@[A-Za-z0-9.-]+",
)
SECRET_ASSIGN = (
    r"(?i)(?<![\w-])[\w-]*(?:secret|passwd|password|api[_-]?key|auth[_-]?token|access[_-]?token)"
    r"[\w-]*\s*[:=]\s*[\"'][^\"'\s]{12,}[\"']",
)
ENTROPY_TOKEN = r"[A-Za-z0-9+/_=-]{32,200}"
ENTROPY_MIN_BITS = 4.2
ENTROPY_MAX_SLASHES = 1
SLUG_WORDS = r"[A-Za-z]{3,}-[A-Za-z0-9]+-[A-Za-z]{3,}"

DOC_STATUS = (
    "not implemented",
    "partly",
    "partially",
    "none yet",
    "not yet",
    "yet",
    "unproven",
    "unmeasured",
    "planned",
    "deferred",
    "TBD",
    "TODO",
    "FIXME",
    "WIP",
    "placeholder",
    "design intent",
    "not exercised",
    "no verifying test",
)
DOC_RETRO = (
    "as built",
    "as-built",
    "retrofit",
    "no longer",
    "previously",
    "used to",
    "originally",
    "was (?:added|changed|dropped|removed|renamed)",
)
DOC_RETRO_ANCHORED = (r"^\s*Dropped:",)
DOC_DIARY = (
    "today",
    "this session",
    "we decided",
    "was decided",
    "for now",
    "after discussion",
    "going forward",
)
PROCESS = (
    "North Star",
    "ledger",
    "playbook",
    "review round",
    "reviewer",
    "gate G[0-9]",
    "definition section",
    "source project",
    "scrutiny",
)
RANKING = (
    "rank",
    "ranks",
    "ranked",
    "ranking",
    "leaderboard",
    "winner",
    "top performer",
    "top-ranked",
    "best quant",
)

PRD_IMPL = (
    r"\bsrc/",
    r"^(?!\s*verified_by:).*\.py\b",
    r"[A-Za-z_]+\.py:[0-9]+",
    r"`[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+`",
)

SPEC_ID = (r"\b(?:PRD|DS|ADR|TS|IP)-[0-9]{3}\b",)
TASK_ID = (r"\b(?:TASK|TOPIC|HUMAN|DEBT|DBT|BUG)-[0-9]+\b",)
TASK_TAG = (r"\[T[0-9]{3}\]",)
CODE_MARKER = (r"\b(?:TODO|FIXME|XXX|HACK)\b",)
DEBUGGER = (r"\bbreakpoint\(\)", r"\bimport i?pdb\b", r"\bi?pdb\.set_trace\(", r"\bset_trace\(\)")
SUPPRESSION = r"#\s*(?:noqa|type:\s*ignore|pyright:\s*ignore|nosec|pragma:\s*no cover)"

COMMIT_SUBJECT = (
    r"^(?:feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)"
    r"(?:\([a-z0-9._/-]+\))?!?: \S"
)
COMMIT_SUBJECT_MAX_LEN = 72
COMMIT_CLAUDE = r"(?i)claude"
COMMIT_COAUTHOR = r"(?i)co-authored-by"
COMMIT_SESSION = r"(?i)session"
# Copyright lives in LICENSE; git's author field already records who wrote each commit.
COMMIT_COPYRIGHT = r"(?i)copyright\s*(?::|\(c\)|©)"

CHECKPOINT_FORMATS = ("FP8", "GPTQ", "AutoRound", "AWQ", "bitsandbytes", "GGUF", "EXL2", "HQQ")
README_DECIMAL = r"(?<![\w.])[0-9]+\.[0-9]{3,}(?![\w.])"
PLACEHOLDERS = (
    r"<(?:repo|your|project|user|owner)[-_ ](?:url|name|username|org|email|repo)>",
    r"\byour[-_](?:username|github|org|repo|name)\b",
    r"\blorem ipsu[m]\b",
    r"\bAdd your description her[e]\b",
    r"\b(?:example|foo)[-_]?(?:user|org)/(?:example|foo|my)[-_]?(?:repo|project)\b",
)
REPEATED_WORD = r"(?i)\b([a-z]{2,})\s+\1\b"
DOC_REPEATED_OK = ("that", "had", "is", "can")
