"""History and onset checks that can trigger a pre-existing condition query."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from ..schema import DocKind, Flag, FlagKind, Group, PageReading, Policy
from .dates import NEVER_REMOVE, add_months, cover_start, months_between, parse_date
from .values import certain

# After this many months of continuous cover a PED cannot be contested except for established
# fraud (IRDAI health insurance master circular, 29 May 2024).
MORATORIUM_MONTHS = 60

# Short names a policy can declare, and how each is written in a summary.
_CONDITION_WORDS: dict[str, str] = {
    "htn": r"htn|hypertensi\w*",
    "diabetes": r"t[12]\s*dm|dm|diabet\w*",
    "asthma": r"asthma\w*",
    "hypothyroidism": r"hypothyroid\w*",
    "copd": r"copd",
    "ckd": r"ckd",
    "cad": r"cad|ihd",
    "epilepsy": r"epilep\w*|seizures?",
}
_CONDITIONS: dict[str, re.Pattern[str]] = {
    name: re.compile(rf"\b(?:{words})\b", re.IGNORECASE) for name, words in _CONDITION_WORDS.items()
}
# Any illness word, so "N years" is read as a duration only next to an illness.
_ILLNESS_RE = re.compile(
    r"\b(?:" + "|".join(_CONDITION_WORDS.values()) + r"|thyroid|kidney|renal|heart|cardiac|"
    r"migraine|arthritis|pain|acidity|gerd|cancer|tb|tuberculosis|stroke|cirrhosis|hepatitis|"
    r"psoriasis|disease|disorder)\b",
    re.IGNORECASE,
)

_KCO = r"k\s*[/.\-\s]?\s*c\s*[/.\-\s]?\s*o"
_HO = r"h\s*[/.\-]\s*o"
_PED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"\b{_KCO}\b", re.IGNORECASE),
    re.compile(r"\bknown[\s\-]+case\s+of\b", re.IGNORECASE),
    re.compile(
        rf"\b(?:{_HO}|history\s+of)\b.*?"
        r"\b(?:for|since)\s+[1-9]\d*\s*(?:years?|yrs?|months?|mos?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bchronic\b", re.IGNORECASE),
    re.compile(r"\blong[\s\-]*standing\b", re.IGNORECASE),
    re.compile(r"\bsince\s+(?:childhood|(?:19|20)\d{2})\b", re.IGNORECASE),
    re.compile(r"\bfor\s+(?:many\s+|several\s+)?years\b", re.IGNORECASE),
)
_YEARS_RE = re.compile(r"(?<![\d.])\d+(?:\.\d+)?\s*(?:years?|yrs?)\b", re.IGNORECASE)
_AGE_BEFORE_RE = re.compile(r"\bage[d]?\s*[:\-]?\s*$", re.IGNORECASE)
_AGE_AFTER_RE = re.compile(r"^\s*(?:old|of\s+age|male|female|[mf])\b|^\s*/\s*[mf]\b", re.IGNORECASE)
_DURATION_BEFORE_RE = re.compile(r"\b(?:for|since|x)\s*$", re.IGNORECASE)
_HISTORY_CONTEXT_RE = re.compile(
    rf"\b(?:{_HO}|history\s+of|{_KCO}|known\s+case|since)\b", re.IGNORECASE
)

_CLAUSE_SEP_RE = re.compile(r"[,;.\n]")
# A negation anywhere earlier in the clause, or "N/" in "N/K/C/O", cancels the match.
_NEGATION_RE = re.compile(
    r"\b(?:no|not|nil|denies|denied|negative\s+for|without|never)\b|\bn\s*/\s*$",
    re.IGNORECASE,
)

_ONSET_PART_RE = re.compile(
    r"(?<![\d.])(\d+(?:\.\d+)?)\s*(days?|weeks?|wks?|months?|mos?|years?|yrs?)\b",
    re.IGNORECASE,
)
_ONSET_SINCE_RE = re.compile(
    r"\bsince\s+(?:(\d{1,2}/\d{1,2}/\d{4})|(?:([a-z]{3})[a-z]*\.?\s+)?((?:19|20)\d{2}))\b",
    re.IGNORECASE,
)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_NEGATIVE_NUM_RE = re.compile(r"-\s*\d")

_BOTH_BRANCHES = (
    "If it is true, do not change it: check you declared it when buying the policy"
    " and ask the doctor to note if it is related to this admission."
    " If it is wrong, ask the treating doctor to fix it in writing with the real date."
)
_ONSET_ACCURACY = "Ask the doctor only to make sure the written duration is accurate."


@dataclass(frozen=True)
class Onset:
    """A written onset: an absolute start ("since March 2019") or a duration before admission."""

    since: date | None = None
    months: int = 0
    days: int = 0

    def start(self, admission: date | None) -> date | None:
        if self.since is not None:
            return self.since
        if admission is None:
            return None
        return add_months(admission, -self.months) - timedelta(days=self.days)


def _clause_id(policy: Policy, topic: str) -> str | None:
    clause = policy.clauses.get(topic)
    return clause.clause_id if clause is not None else None


def _negated(text: str, start: int) -> bool:
    clause_start = 0
    for sep in _CLAUSE_SEP_RE.finditer(text, 0, start):
        clause_start = sep.end()
    return _NEGATION_RE.search(text[clause_start:start]) is not None


def _years_is_duration(text: str, match: re.Match[str]) -> bool:
    if _AGE_BEFORE_RE.search(text[: match.start()]) or _AGE_AFTER_RE.match(text[match.end() :]):
        return False
    return bool(
        _DURATION_BEFORE_RE.search(text[: match.start()])
        or _ILLNESS_RE.search(text)
        or _HISTORY_CONTEXT_RE.search(text)
    )


def _has_ped_phrase(text: str) -> bool:
    for pattern in _PED_PATTERNS:
        if any(not _negated(text, m.start()) for m in pattern.finditer(text)):
            return True
    return any(
        _years_is_duration(text, m) and not _negated(text, m.start())
        for m in _YEARS_RE.finditer(text)
    )


def _is_declared(text: str | None, declared: tuple[str, ...]) -> bool:
    """True when every condition named in text is one the family declared."""
    if not text or not declared:
        return False
    named = {name for name, pattern in _CONDITIONS.items() if pattern.search(text)}
    named |= {
        d
        for d in declared
        if d not in _CONDITIONS and re.search(rf"\b{re.escape(d)}\b", text, re.IGNORECASE)
    }
    return bool(named) and named <= set(declared)


def parse_onset(text: str) -> Onset | None:
    """Parse "3 years", "1.5 yrs", "1 year 2 months" or "since March 2019"; None if unclear."""
    if _NEGATIVE_NUM_RE.search(text):
        return None
    since = _ONSET_SINCE_RE.search(text)
    if since is not None:
        exact, month_name, year = since.groups()
        if exact:
            parsed = parse_date(exact)
            return Onset(since=parsed) if parsed else None
        if month_name and month_name.lower() not in _MONTHS:
            return None
        month = _MONTHS.index(month_name.lower()) + 1 if month_name else 1
        return Onset(since=date(int(year), month, 1))
    matches = list(_ONSET_PART_RE.finditer(text))
    if not matches:
        return None
    months = 0.0
    days = 0.0
    for match in matches:
        count = float(match.group(1))
        unit = match.group(2).lower()
        if unit.startswith("day"):
            days += count
        elif unit.startswith(("week", "wk")):
            days += count * 7
        elif unit.startswith(("month", "mo")):
            months += count
        else:
            months += count * 12
    whole = int(months)
    # Only a fractional month left over (as in "2.5 months") is counted as 30 days.
    return Onset(months=whole, days=round(days + (months - whole) * 30))


def onset_start(text: str, admission: date | None) -> date | None:
    """The date a written onset points back to, or None if it cannot be worked out."""
    onset = parse_onset(text)
    return onset.start(admission) if onset is not None else None


def _admission(readings: list[PageReading], page: PageReading) -> date | None:
    """Admission date from this page, else any other page; only values both reads agree on."""
    for candidate in [page, *readings]:
        parsed = parse_date(certain(candidate.fields.get("admission_date")))
        if parsed is not None:
            return parsed
    return None


def _tier_flag(
    kind: FlagKind,
    page_id: str,
    field: str,
    evidence: str,
    lead: str,
    advice: str,
    policy: Policy,
    admission: date | None,
    declared: bool,
) -> Flag | None:
    """Word a PED flag by how long the family has been continuously covered at admission."""
    start = cover_start(policy)
    months = months_between(start, admission) if start and admission else None
    wait = policy.ped_waiting_months
    group = Group.ASK_HOSPITAL
    if months is None:
        head = "PED waiting period may apply; cover length could not be checked."
    elif months < wait:
        head = f"PED waiting period may apply: {months} months of cover, wait is {wait}."
    elif months >= MORATORIUM_MONTHS:
        group = Group.INFO
        head = (
            f"For information: after {months} months of continuous cover this cannot be"
            " contested except for established fraud (IRDAI master circular, 29 May 2024)."
        )
        lead = advice = ""
    elif declared:
        return None
    else:
        head = "Non-disclosure risk: check your proposal form."
    reason = " ".join(part for part in (head, lead, advice, NEVER_REMOVE) if part)
    return Flag(
        kind=kind,
        group=group,
        page_id=page_id,
        field=field,
        evidence=evidence,
        reason=reason,
        clause_id=_clause_id(policy, "ped"),
    )


def check_ped_phrase(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag discharge-summary history lines that read as a long-standing condition."""
    flags: list[Flag] = []
    for page in readings:
        if page.kind is not DocKind.DISCHARGE_SUMMARY:
            continue
        for line in page.history_lines:
            text = certain(line)
            if text is None or not _has_ped_phrase(text):
                continue
            flag = _tier_flag(
                FlagKind.PED_PHRASE,
                page.page_id,
                "history_lines",
                text,
                "This line reads like a long-standing condition.",
                _BOTH_BRANCHES,
                policy,
                _admission(readings, page),
                _is_declared(text, policy.declared_conditions),
            )
            if flag is not None:
                flags.append(flag)
    return flags


def check_onset_before_policy(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag summaries whose written onset goes back before continuous cover began."""
    start = cover_start(policy)
    if start is None:
        return []

    flags: list[Flag] = []
    for page in readings:
        if page.kind is not DocKind.DISCHARGE_SUMMARY:
            continue
        onset_text = certain(page.fields.get("onset"))
        if onset_text is None:
            continue
        admission = _admission(readings, page)
        onset = onset_start(onset_text, admission)
        if onset is None or onset >= start:
            continue
        flag = _tier_flag(
            FlagKind.ONSET_BEFORE_POLICY,
            page.page_id,
            "onset",
            onset_text,
            "The written symptom duration goes back before your cover began.",
            _ONSET_ACCURACY,
            policy,
            admission,
            _is_declared(certain(page.fields.get("diagnosis")), policy.declared_conditions),
        )
        if flag is not None:
            flags.append(flag)
    return flags
