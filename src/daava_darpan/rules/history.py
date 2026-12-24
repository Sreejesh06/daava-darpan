"""History and onset checks that can trigger a pre-existing condition query."""

from __future__ import annotations

import re
from datetime import timedelta

from ..schema import DocKind, Flag, FlagKind, Group, PageReading, Policy, Status
from .dates import NEVER_REMOVE, parse_date

_PED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bk\s*[/.\-\s]?\s*c\s*[/.\-\s]?\s*o\b", re.IGNORECASE),
    re.compile(r"\bknown[\s\-]+case\s+of\b", re.IGNORECASE),
    re.compile(
        r"\b(?:h\s*[/.\-]\s*o|history\s+of)\b.*?"
        r"\b(?:for|since)\s+[1-9]\d*\s*(?:years?|yrs?|months?|mos?)\b",
        re.IGNORECASE,
    ),
    # Ignore ages like "45 years old" while matching duration phrases like "3 years" or "2 yrs".
    re.compile(r"\b(?:[1-9]\d*(?:\.\d+)?|0\.\d+)\s*(?:years?|yrs?)\b(?!\s*old\b)", re.IGNORECASE),
    re.compile(r"\bchronic\b", re.IGNORECASE),
    re.compile(r"\blong[\s\-]*standing\b", re.IGNORECASE),
    re.compile(r"\bsince\s+childhood\b", re.IGNORECASE),
    re.compile(r"\bfor\s+(?:many\s+|several\s+)?years\b", re.IGNORECASE),
)

_CLAUSE_SEP_RE = re.compile(r"[,;.\n]")
_CLAUSE_NEGATION_RE = re.compile(
    r"^\s*(?:no|not|nil|denies|denied|negative\s+for|without)\b",
    re.IGNORECASE,
)

_ONSET_PART_RE = re.compile(
    r"\b(\d+)\s*(days?|weeks?|wks?|months?|mos?|years?|yrs?)\b",
    re.IGNORECASE,
)
_NEGATIVE_NUM_RE = re.compile(r"-\s*\d")

_BOTH_BRANCHES = (
    "If it is true, do not change it: check you declared it when buying the policy,"
    " and ask the doctor to note whether it is related to this admission."
    " If it is wrong, ask the treating doctor to fix the record in writing, with the real date."
)
_ONSET_ACCURACY = "Ask the doctor only to make sure the written duration is accurate."


def _clause_id(policy: Policy, topic: str) -> str | None:
    clause = policy.clauses.get(topic)
    return clause.clause_id if clause is not None else None


def _has_ped_phrase(text: str) -> bool:
    for pattern in _PED_PATTERNS:
        for match in pattern.finditer(text):
            clause_start = 0
            for sep in _CLAUSE_SEP_RE.finditer(text, 0, match.start()):
                clause_start = sep.end()
            if not _CLAUSE_NEGATION_RE.match(text[clause_start:]):
                return True
    return False


def _parse_onset_days(text: str) -> int | None:
    # shortcut: month = 30d, year = 365d; upgrade to calendar deltas if exact boundaries matter
    if _NEGATIVE_NUM_RE.search(text):
        return None
    matches = list(_ONSET_PART_RE.finditer(text))
    if not matches:
        return None
    total_days = 0
    for match in matches:
        count = int(match.group(1))
        unit = match.group(2).lower()
        if unit.startswith("day"):
            total_days += count
        elif unit.startswith(("week", "wk")):
            total_days += count * 7
        elif unit.startswith(("month", "mo")):
            total_days += count * 30
        elif unit.startswith(("year", "yr")):
            total_days += count * 365
    return total_days


def check_ped_phrase(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag discharge-summary history lines that read as a long-standing condition."""
    flags: list[Flag] = []
    cid = _clause_id(policy, "ped")
    for page in readings:
        if page.kind is not DocKind.DISCHARGE_SUMMARY:
            continue
        for line in page.history_lines:
            if line.status is Status.ABSTAIN or line.text is None:
                continue
            if _has_ped_phrase(line.text):
                flags.append(
                    Flag(
                        kind=FlagKind.PED_PHRASE,
                        group=Group.ASK_HOSPITAL,
                        page_id=page.page_id,
                        field="history_lines",
                        evidence=line.text,
                        reason=(
                            "This history line reads like a long-standing condition."
                            f" {_BOTH_BRANCHES} {NEVER_REMOVE}"
                        ),
                        clause_id=cid,
                    )
                )
    return flags


def check_onset_before_policy(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag summaries whose symptom onset falls before the policy start date."""
    policy_start = parse_date(policy.start_date)
    if policy_start is None:
        return []

    flags: list[Flag] = []
    cid = _clause_id(policy, "ped")
    for page in readings:
        if page.kind is not DocKind.DISCHARGE_SUMMARY:
            continue
        onset_val = page.fields.get("onset")
        adm_val = page.fields.get("admission_date")
        if (
            onset_val is None
            or onset_val.status is Status.ABSTAIN
            or onset_val.text is None
            or adm_val is None
            or adm_val.status is Status.ABSTAIN
            or adm_val.text is None
        ):
            continue
        admission_date = parse_date(adm_val.text)
        onset_days = _parse_onset_days(onset_val.text)
        if admission_date is None or onset_days is None:
            continue
        if admission_date - timedelta(days=onset_days) < policy_start:
            flags.append(
                Flag(
                    kind=FlagKind.ONSET_BEFORE_POLICY,
                    group=Group.ASK_HOSPITAL,
                    page_id=page.page_id,
                    field="onset",
                    evidence=onset_val.text,
                    reason=(
                        "The written symptom duration goes back before your policy started."
                        f" {_ONSET_ACCURACY} {NEVER_REMOVE}"
                    ),
                    clause_id=cid,
                )
            )
    return flags
