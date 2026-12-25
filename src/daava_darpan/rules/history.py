"""History, onset and old-prescription checks that can raise a pre-existing condition query."""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, timedelta

from ..schema import DocKind, Flag, FlagKind, Group, PageReading, Policy
from .dates import add_months, cover_start, months_between, parse_date
from .values import certain

# After this many months of continuous cover a claim cannot be contested for non-disclosure,
# except for established fraud. It holds for the sum insured of the first policy; an increase
# starts its own 60 months.
MORATORIUM_MONTHS = 60
MORATORIUM_SOURCE = "IRDAI (Insurance Products) Regulations 2024, Sch III para 8"
# Sch III para 1.6 makes an illness "pre-existing" if found within 36 months before cover.
# That look-back is not modelled: anything before cover start counts.

# Short names a policy can declare (see policy.CONDITION_ALIASES), and how each is written.
_CONDITION_WORDS: dict[str, str] = {
    "htn": r"htn|hypertensi\w*",
    "diabetes": r"t[12]\s*dm|dm\s?[12]|dm|diabet\w*",
    "asthma": r"(?:bronchial\s+)?asthma\w*",
    "hypothyroidism": r"hypothyroid\w*|thyroid(?:\s+disorder)?",
    "copd": r"copd",
    "ckd": r"ckd|chronic\s+kidney\s+disease",
    "cad": r"cad|ihd|coronary\s+artery\s+disease",
    "epilepsy": r"epilep\w*|seizures?(?:\s+disorder)?",
}
_CONDITIONS: dict[str, re.Pattern[str]] = {
    name: re.compile(rf"\b(?:{words})\b", re.IGNORECASE) for name, words in _CONDITION_WORDS.items()
}
_LABELS: dict[str, str] = {
    "htn": "high BP",
    "diabetes": "diabetes",
    "asthma": "asthma",
    "hypothyroidism": "thyroid disease",
    "copd": "COPD",
    "ckd": "kidney disease",
    "cad": "heart disease",
    "epilepsy": "epilepsy",
}
# Any illness word, so "N years" is read as a duration only next to an illness.
_ILLNESS_WORDS = (
    "|".join(_CONDITION_WORDS.values()) + r"|thyroid|kidney|renal|heart|cardiac|"
    r"migraine|arthritis|pain|acidity|gerd|cancer|tb|tuberculosis|stroke|cirrhosis|hepatitis|"
    r"psoriasis|disease|disorder"
)
_ILLNESS_RE = re.compile(rf"\b(?:{_ILLNESS_WORDS})\b", re.IGNORECASE)

_KCO = r"k\s*[/.\-\s]?\s*c\s*[/.\-\s]?\s*o"
_HO = r"h\s*[/.\-]\s*o"
# (pattern, negated only by a nearby word). "k/c/o" and "known case of" are usually written
# right after their negation ("no k/c/o", "not a known case of"), so a negation further back
# ("No alcohol or smoking k/c/o DM") does not cancel them.
_PED_PATTERNS: tuple[tuple[re.Pattern[str], bool], ...] = (
    (re.compile(rf"\b{_KCO}\b", re.IGNORECASE), True),
    (re.compile(r"\bknown[\s\-]+case\s+of\b", re.IGNORECASE), True),
    (
        re.compile(
            rf"\b(?:{_HO}|history\s+of)\b.*?"
            r"\b(?:for|since)\s+[1-9]\d*\s*(?:years?|yrs?|months?|mos?)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    (re.compile(rf"\bchronic\s+(?:[a-z]+\s+){{0,2}}?(?:{_ILLNESS_WORDS})\b", re.IGNORECASE), False),
    (re.compile(r"\blong[\s\-]*standing\b", re.IGNORECASE), False),
    (re.compile(r"\bsince\s+(?:childhood|(?:19|20)\d{2})\b", re.IGNORECASE), False),
    (re.compile(r"\bfor\s+(?:many\s+|several\s+)?years\b", re.IGNORECASE), False),
)
_YEARS_RE = re.compile(r"(?<![\d.])\d+(?:\.\d+)?\s*(?:years?|yrs?)\b", re.IGNORECASE)
_AGE_BEFORE_RE = re.compile(r"\bage[d]?\s*[:\-]?\s*$", re.IGNORECASE)
_AGE_AFTER_RE = re.compile(r"^\s*(?:old|of\s+age|male|female|[mf])\b|^\s*/\s*[mf]\b", re.IGNORECASE)
_DURATION_BEFORE_RE = re.compile(r"\b(?:for|since|x)\s*$", re.IGNORECASE)
_HISTORY_CONTEXT_RE = re.compile(
    rf"\b(?:{_HO}|history\s+of|{_KCO}|known\s+case|since)\b", re.IGNORECASE
)
# The word naming what a "k/c/o" line is about, after modifiers that say nothing about it.
_KCO_SUBJECT_RE = re.compile(
    rf"\b(?:{_KCO}|known[\s\-]+case\s+of)\b[\s:\-]*"
    r"(?:(?:type\s*(?:[12]|i{1,2})|bronchial|essential|primary|systemic|uncontrolled|controlled)"
    r"\s+)*([a-z][a-z0-9]*)",
    re.IGNORECASE,
)

# Punctuation and contrast words end the reach of an earlier negation.
_CLAUSE_BREAK_RE = re.compile(
    r"[,;.\n]|\b(?:except|apart\s+from|but|other\s+than|besides)\b", re.IGNORECASE
)
_NEGATION_RE = re.compile(
    r"\b(?:no(?!\.?\s*\d)|not|nil|denies|denied|negative\s+for|without|never)\b",
    re.IGNORECASE,
)
_ATTACHED_NEGATION_RE = re.compile(r"\bn\s*/\s*$", re.IGNORECASE)  # the "N/" in "N/K/C/O"
_NEGATOR_WORDS = frozenset({"no", "not", "nil", "denies", "denied", "negative", "without", "never"})
_NEAR_WORDS = 3
# A line about a relative ("Father k/c/o HTN", "Mother - DM") is not the patient's history.
# The relative must open the clause; "Mother of two" is about the patient.
_RELATIVE_RE = re.compile(
    r"^\W*(?:father|mother|parents?|brothers?|sisters?|siblings?|grand(?:father|mother))\b"
    r"(?!\s+of\b)",
    re.IGNORECASE,
)
# A family history heading ("Family h/o", "FH:", "F/H/O") covers the rest of its sentence.
_FAMILY_HEADING_RE = re.compile(
    rf"\W*(?:family\s+(?:history|{_HO})|f\s*/?\s*h(?:\s*/\s*o)?)\b", re.IGNORECASE
)
_SENTENCE_BREAK_RE = re.compile(r"[;\n]|\.(?:\s|$)")

_UNITS = r"days?|weeks?|wks?|months?|mos?|years?|yrs?"
_ONSET_PART_RE = re.compile(rf"(?<![\d.])(\d+(?:\.\d+)?)\s*({_UNITS})\b", re.IGNORECASE)
_ONSET_RANGE_RE = re.compile(
    rf"(?<![\d.])\d+(?:\.\d+)?\s*(?:-|to)\s*(\d+(?:\.\d+)?)(?=\s*(?:{_UNITS})\b)", re.IGNORECASE
)
_ONSET_SINCE_RE = re.compile(
    r"\bsince\s+(?:(\d{1,2}/\d{1,2}/\d{4})|(?:([a-z]{3})[a-z]*\.?\s+)?((?:19|20)\d{2}))\b",
    re.IGNORECASE,
)
_FEW_DAYS_RE = re.compile(r"\bfew\s+days\b", re.IGNORECASE)
_YESTERDAY_RE = re.compile(r"\byesterday\b", re.IGNORECASE)
_TODAY_RE = re.compile(r"\b(?:today|morning|tonight)\b", re.IGNORECASE)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_NEGATIVE_NUM_RE = re.compile(r"-\s*\d")
_SEGMENT_RE = re.compile(r"[,;]")

# Reason templates. Each reason stays within 40 words and 3 sentences.
_MORATORIUM = (
    "After 5 years of continuous cover, the insurer cannot reject this claim or cancel the"
    " policy for not mentioning {cond}, unless it proves fraud."
    " This holds for the sum insured you first took; other limits still apply."
)
_BEFORE_COVER = (
    "The admission date {admission} is before your cover began on {cover}."
    " Check the dates on the summary and the policy."
)
_UNKNOWN_WAIT = (
    "A waiting period may apply to {cond}: cover length could not be checked because the"
    " admission date is unclear."
)
_RELATED = "Ask the doctor to note in writing whether this admission was caused by {cond}."
_UNDER_WAIT = (
    "Your policy may not pay for care of {cond} until {wait_end}."
    " Other waiting periods in your policy may still apply."
)
_WAIT_MAY_APPLY = "A waiting period may also apply."
_UNDISCLOSED = (
    "if your proposal form leaves out {cond}, the insurer may reject this claim or cancel"
    " your cover."
)
_UNCONFIRMED = "Admission date unclear, but "
_TELL = "If so, tell the insurer now."
_OLDER_RECORDS = "If the summary is wrong, show older records with the real date."
_ONSET_UNDER_WAIT = (
    "Summary says this illness has been present {phrase}, before your cover began on {cover}."
    " If that is wrong, ask the doctor to correct it in writing and sign it."
    " If it is right, leave it."
)
_ONSET_AFTER_WAIT = "Summary says this illness began before your cover."
_RX_LEAD = "This prescription is dated {date}, before your continuous cover began on {cover}."
_RX_UNDER_WAIT = (
    "If it is for the illness treated now, your policy may not pay until {wait_end}."
    " Make sure your proposal form lists that illness."
)
_RX_UNKNOWN = (
    "A waiting period may apply; cover length could not be checked because the admission"
    " date is unclear."
)
_STRADDLE = (
    "We could not tell if {cond} began before your cover started on {cover}."
    " Check older records for when it began."
)

# Cover tiers at admission, in the order they are tested.
_BEFORE, _MORATORIUM_TIER, _UNKNOWN, _UNDER_WAIT_TIER, _AFTER_WAIT = (
    "before_cover",
    "moratorium",
    "unknown",
    "under_wait",
    "after_wait",
)


@dataclass(frozen=True)
class Onset:
    """A written onset: a calendar span ("since March 2019") or a duration before admission."""

    since: date | None = None
    until: date | None = None  # last day a calendar onset can mean: "since 2019" -> 31/12/2019
    months: int = 0
    days: int = 0

    def start(self, admission: date | None) -> date | None:
        if self.since is not None:
            return self.since
        if admission is None:
            return None
        return add_months(admission, -self.months) - timedelta(days=self.days)

    def end(self, admission: date | None) -> date | None:
        if self.since is not None:
            return self.until or self.since
        return self.start(admission)


def _clause_id(policy: Policy, topic: str) -> str | None:
    clause = policy.clauses.get(topic)
    return clause.clause_id if clause is not None else None


def _fmt(d: date) -> str:
    return d.strftime("%d/%m/%Y")


def _about_family(text: str, start: int, before: str) -> bool:
    if _RELATIVE_RE.match(before):
        return True
    sentence_start = 0
    for brk in _SENTENCE_BREAK_RE.finditer(text, 0, start):
        sentence_start = brk.end()
    # The heading can overlap the match itself (the "h/o" in "F/H/O DM since 20 yrs").
    return _FAMILY_HEADING_RE.match(text, sentence_start) is not None


def _negated(text: str, start: int, near: bool) -> bool:
    clause_start = 0
    for brk in _CLAUSE_BREAK_RE.finditer(text, 0, start):
        clause_start = brk.end()
    before = text[clause_start:start]
    if _ATTACHED_NEGATION_RE.search(before) or _about_family(text, start, before):
        return True
    if not near:
        return _NEGATION_RE.search(before) is not None
    words = re.findall(r"[a-z0-9]+", before.lower())[-_NEAR_WORDS:]
    for i, word in enumerate(words):
        if word not in _NEGATOR_WORDS:
            continue
        if word == "no" and i + 1 < len(words) and words[i + 1].isdigit():
            continue  # "UHID No 4521" is a number, not a negation
        return True
    return False


def _years_is_duration(text: str, match: re.Match[str]) -> bool:
    if _AGE_BEFORE_RE.search(text[: match.start()]) or _AGE_AFTER_RE.match(text[match.end() :]):
        return False
    return bool(
        _DURATION_BEFORE_RE.search(text[: match.start()])
        or _ILLNESS_RE.search(text)
        or _HISTORY_CONTEXT_RE.search(text)
    )


def _has_ped_phrase(text: str) -> bool:
    for pattern, near in _PED_PATTERNS:
        if any(not _negated(text, m.start(), near) for m in pattern.finditer(text)):
            return True
    return any(
        _years_is_duration(text, m) and not _negated(text, m.start(), False)
        for m in _YEARS_RE.finditer(text)
    )


def _conditions_in(text: str) -> tuple[set[str], bool]:
    """Declarable conditions named in text, and whether any other illness is named too."""
    keys: set[str] = set()
    spans: list[tuple[int, int]] = []
    for name, pattern in _CONDITIONS.items():
        for match in pattern.finditer(text):
            keys.add(name)
            spans.append(match.span())

    def covered(span: tuple[int, int]) -> bool:
        return any(lo <= span[0] and span[1] <= hi for lo, hi in spans)

    other = any(not covered(m.span()) for m in _ILLNESS_RE.finditer(text))
    other = other or any(not covered(m.span(1)) for m in _KCO_SUBJECT_RE.finditer(text))
    return keys, other


def _is_declared(text: str | None, declared: tuple[str, ...]) -> bool:
    """True when every illness named in text is one the family declared."""
    if not text or not declared:
        return False
    keys, other = _conditions_in(text)
    return bool(keys) and not other and keys <= set(declared)


def _condition_label(texts: list[str]) -> str:
    keys: set[str] = set()
    other = False
    for text in texts:
        found, extra = _conditions_in(text)
        keys |= found
        other = other or extra
    if len(keys) == 1 and not other:
        return _LABELS[next(iter(keys))]
    return "these conditions" if len(keys) + other > 1 else "this condition"


def parse_onset(text: str) -> Onset | None:
    """Parse "3 years", "2-3 yrs", "yesterday", "since March 2019" and the like; None if unclear."""
    since = _ONSET_SINCE_RE.search(text)
    if since is not None:
        exact, month_name, year_text = since.groups()
        if exact:
            parsed = parse_date(exact)
            return Onset(since=parsed, until=parsed) if parsed else None
        if month_name and month_name.lower() not in _MONTHS:
            return None
        year = int(year_text)
        if not month_name:
            return Onset(since=date(year, 1, 1), until=date(year, 12, 31))
        month = _MONTHS.index(month_name.lower()) + 1
        last = calendar.monthrange(year, month)[1]
        return Onset(since=date(year, month, 1), until=date(year, month, last))
    text = _ONSET_RANGE_RE.sub(r"\1", text)  # "2-3 years": the longer end is the safe reading
    if _NEGATIVE_NUM_RE.search(text):
        return None
    matches = list(_ONSET_PART_RE.finditer(text))
    if not matches:
        if _FEW_DAYS_RE.search(text):
            return Onset(days=7)
        if _YESTERDAY_RE.search(text):
            return Onset(days=1)
        if _TODAY_RE.search(text):
            return Onset()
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
    """The earliest date a written onset points back to, or None if it cannot be worked out."""
    onset = parse_onset(text)
    return onset.start(admission) if onset is not None else None


def _timing(onset: Onset | None, admission: date | None, cover: date) -> str | None:
    """ "before", "after" or "straddle" cover start; None when it cannot be worked out."""
    if onset is None:
        return None
    first, last = onset.start(admission), onset.end(admission)
    if first is None or last is None:
        return None
    if first >= cover:
        return "after"
    return "before" if last < cover else "straddle"


def _line_timing(text: str, admission: date | None, cover: date) -> str:
    """When a history line's condition began, judged per comma-separated part that names it."""
    timings = [
        _timing(parse_onset(part), admission, cover)
        for part in _SEGMENT_RE.split(text)
        if _has_ped_phrase(part)
    ]
    if not timings or None in timings or "before" in timings:
        return "before"
    return "straddle" if "straddle" in timings else "after"


def _admission(readings: list[PageReading], page: PageReading) -> date | None:
    """Admission date from this page, else any other page; only values both reads agree on."""
    for candidate in [page, *readings]:
        parsed = parse_date(certain(candidate.fields.get("admission_date")))
        if parsed is not None:
            return parsed
    return None


def _tier(policy: Policy, admission: date | None) -> tuple[str, bool]:
    """Cover tier at admission, and whether it rests on a confirmed admission date."""
    start = cover_start(policy)
    if start is None:
        return _UNKNOWN, False
    if admission is not None:
        months, confirmed = months_between(start, admission), True
    else:
        # Assumes the admission is not before the current policy's start date, so cover at
        # admission is at least the months from first inception to that date.
        current = parse_date(policy.start_date)
        if current is None:
            return _UNKNOWN, False
        months, confirmed = months_between(start, current), False
    if months < 0:
        return _BEFORE, confirmed
    if months >= MORATORIUM_MONTHS:
        return _MORATORIUM_TIER, confirmed
    if months < policy.ped_waiting_months:
        return (_UNDER_WAIT_TIER if confirmed else _UNKNOWN), confirmed
    return _AFTER_WAIT, confirmed


def _undisclosed(cond: str, confirmed: bool) -> str:
    text = _UNDISCLOSED.format(cond=cond)
    return _UNCONFIRMED + text if not confirmed else text[0].upper() + text[1:]


def _tier_flag(
    kind: FlagKind,
    page_id: str,
    field: str,
    evidence: str,
    policy: Policy,
    tier: str,
    reason: str,
) -> Flag:
    group = {_BEFORE: Group.MISMATCH, _MORATORIUM_TIER: Group.INFO, _AFTER_WAIT: Group.MISMATCH}
    clause = {_BEFORE: None, _MORATORIUM_TIER: "moratorium"}.get(tier, "ped")
    if tier == _MORATORIUM_TIER:
        evidence = f"{evidence} | {MORATORIUM_SOURCE}"
    return Flag(
        kind=kind,
        group=group.get(tier, Group.ASK_HOSPITAL),
        page_id=page_id,
        field=field,
        evidence=evidence,
        reason=reason,
        clause_id=_clause_id(policy, clause) if clause else None,
    )


def _common_reason(tier: str, cond: str, policy: Policy, admission: date | None) -> str | None:
    """Wording shared by every subject for the tiers that do not depend on it."""
    if tier == _BEFORE and admission is not None:
        start = cover_start(policy)
        assert start is not None
        return _BEFORE_COVER.format(admission=_fmt(admission), cover=_fmt(start))
    if tier == _MORATORIUM_TIER:
        return _MORATORIUM.format(cond=cond)
    return None


def _wait_end(policy: Policy) -> str:
    start = cover_start(policy)
    assert start is not None
    return _fmt(add_months(start, policy.ped_waiting_months))


def check_ped_phrase(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """One flag per discharge summary listing the history lines that read as long-standing."""
    cover = cover_start(policy)
    if cover is None:
        return []
    flags: list[Flag] = []
    for page in readings:
        if page.kind is not DocKind.DISCHARGE_SUMMARY:
            continue
        admission = _admission(readings, page)
        before: list[str] = []
        straddle: list[str] = []
        for line in page.history_lines:
            text = certain(line)
            if text is None or not _has_ped_phrase(text):
                continue
            timing = _line_timing(text, admission, cover)
            if timing == "before":
                before.append(text)
            elif timing == "straddle":
                straddle.append(text)

        tier, confirmed = _tier(policy, admission)
        if tier == _AFTER_WAIT:
            before = [t for t in before if not _is_declared(t, policy.declared_conditions)]
        if before:
            cond = _condition_label(before)
            reason = _common_reason(tier, cond, policy, admission)
            if reason is None and tier == _UNKNOWN:
                reason = " ".join((_UNKNOWN_WAIT, _RELATED)).format(cond=cond)
            elif reason is None and tier == _UNDER_WAIT_TIER:
                # The wait ends on a date only for a declared condition (Sch III para 7 and
                # Excl01(d)); an undeclared one may never be paid.
                if all(_is_declared(t, policy.declared_conditions) for t in before):
                    parts = (_UNDER_WAIT, _RELATED)
                else:
                    parts = (_undisclosed(cond, confirmed), _WAIT_MAY_APPLY, _RELATED)
                reason = " ".join(parts).format(cond=cond, wait_end=_wait_end(policy))
            elif reason is None:
                reason = " ".join((_undisclosed(cond, confirmed), _TELL, _OLDER_RECORDS))
            flags.append(
                _tier_flag(
                    FlagKind.PED_PHRASE,
                    page.page_id,
                    "history_lines",
                    " | ".join(before),
                    policy,
                    tier,
                    reason,
                )
            )
        if straddle:
            flags.append(
                Flag(
                    kind=FlagKind.UNREADABLE,
                    group=Group.CANNOT_READ,
                    page_id=page.page_id,
                    field="history_lines",
                    evidence=" | ".join(straddle),
                    reason=_STRADDLE.format(cond=_condition_label(straddle), cover=_fmt(cover)),
                )
            )
    return flags


def _onset_phrase(text: str) -> str:
    text = text.strip()
    return text if re.match(r"(?:for|since)\b", text, re.IGNORECASE) else f"for {text}"


def check_onset_before_policy(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag summaries whose written onset ends before continuous cover began."""
    cover = cover_start(policy)
    if cover is None:
        return []

    flags: list[Flag] = []
    for page in readings:
        if page.kind is not DocKind.DISCHARGE_SUMMARY:
            continue
        onset_text = certain(page.fields.get("onset"))
        if onset_text is None:
            continue
        admission = _admission(readings, page)
        if _timing(parse_onset(onset_text), admission, cover) != "before":
            continue
        tier, confirmed = _tier(policy, admission)
        diagnosis = certain(page.fields.get("diagnosis"))
        if tier == _AFTER_WAIT and _is_declared(diagnosis, policy.declared_conditions):
            continue
        reason = _common_reason(tier, "this illness", policy, admission)
        if reason is None and tier == _AFTER_WAIT:
            reason = " ".join((_ONSET_AFTER_WAIT, _undisclosed("this illness", confirmed), _TELL))
        elif reason is None:
            reason = _ONSET_UNDER_WAIT.format(phrase=_onset_phrase(onset_text), cover=_fmt(cover))
        flags.append(
            _tier_flag(
                FlagKind.ONSET_BEFORE_POLICY,
                page.page_id,
                "onset",
                onset_text,
                policy,
                tier,
                reason,
            )
        )
    return flags


def check_prescription_before_cover(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag prescriptions dated before continuous cover began, worded by cover tier."""
    cover = cover_start(policy)
    if cover is None:
        return []
    flags: list[Flag] = []
    for page in readings:
        if page.kind is not DocKind.PRESCRIPTION:
            continue
        rx_raw = certain(page.fields.get("prescription_date"))
        rx_date = parse_date(rx_raw)
        if rx_raw is None or rx_date is None or rx_date >= cover:
            continue
        admission = _admission(readings, page)
        tier, confirmed = _tier(policy, admission)
        lead = _RX_LEAD.format(date=rx_raw, cover=_fmt(cover))
        reason = _common_reason(tier, "an earlier illness", policy, admission)
        if reason is None and tier == _UNKNOWN:
            reason = f"{lead} {_RX_UNKNOWN}"
        elif reason is None and tier == _UNDER_WAIT_TIER:
            reason = f"{lead} {_RX_UNDER_WAIT.format(wait_end=_wait_end(policy))}"
        elif reason is None:
            reason = " ".join((lead, _undisclosed("that illness", confirmed), _TELL))
        flags.append(
            _tier_flag(
                FlagKind.ONSET_BEFORE_POLICY,
                page.page_id,
                "prescription_date",
                rx_raw,
                policy,
                tier,
                reason,
            )
        )
    return flags
