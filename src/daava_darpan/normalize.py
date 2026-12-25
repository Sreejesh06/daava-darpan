"""Shared date, rupee amount and yes/no normalisation for reader gating and evaluation."""

from __future__ import annotations

import re
from datetime import date

_DMY_RE = re.compile(r"^(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{4}|\d{2})$")
_YMD_RE = re.compile(r"^(\d{4})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{1,2})$")
_D_MON_Y_RE = re.compile(
    r"^(\d{1,2})(?:st|nd|rd|th)?[\s\-/.,]*([a-z]+)\.?[\s\-/.,]*(\d{4}|\d{2})$", re.IGNORECASE
)
_MON_D_Y_RE = re.compile(
    r"^([a-z]+)\.?\s*(\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(\d{4}|\d{2})$", re.IGNORECASE
)
_TIME_RE = re.compile(
    r"(?:[\s,]+(?:at\s+)?|T)\d{1,2}[:.]\d{2}(?:[:.]\d{2})?\s*(?:[ap]\.?\s*m\.?|hrs?\.?)?$",
    re.IGNORECASE,
)
_MONTHS = (
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december",
)  # fmt: skip
_CURRENCY_PREFIX_RE = re.compile(r"^(?:₹|rs\.?|inr)\s*", re.IGNORECASE)
_CURRENCY_SUFFIX_RE = re.compile(
    r"(?:\s*(?:₹|rs\.?|inr|/-|only|/\s*day|per\s+day))+$", re.IGNORECASE
)
_AMOUNT_DIGITS_RE = re.compile(r"^(\d+)(?:\.(\d{1,2}))?$")
# A 2-digit year above this is 19YY, otherwise 20YY. Fixed so a reading never changes with the
# calendar; 27 keeps dates written up to next year (2027) in this century.
TWO_DIGIT_YEAR_PIVOT = 27

YESNO_FIELDS = frozenset({"hospital_stamp", "doctor_signature"})
# Answers that say the model does not know; these must never become a certain "no".
_HEDGES = (
    "not sure", "unsure", "not applicable", "not visible", "not seen", "can t say", "cant say",
    "cannot say",
)  # fmt: skip
_NO_PHRASES = (
    "not signed", "unsigned", "not stamped", "no stamp", "without stamp", "no signature",
    "without signature", "not present", "no seal", "without seal",
)  # fmt: skip
_NO_WORDS = frozenset({"no", "n", "absent", "missing", "false"})
_YES_WORDS = frozenset({"yes", "y", "present", "true", "available", "signed", "stamped"})
# Words that name what a yes/no field asks about, so a two-part answer can be split per field.
_FIELD_WORDS = {
    "doctor_signature": frozenset({"signature", "signed", "sign", "unsigned"}),
    "hospital_stamp": frozenset({"stamp", "stamped", "seal", "unstamped"}),
}
_CLAUSE_SPLIT_RE = re.compile(r"[,;]|\b(?:but|and|while)\b")


def _month(name: str) -> int | None:
    """Month number for a full or abbreviated English month name ("Mar", "Sept", "March")."""
    word = name.casefold()
    if word == "sept":
        return 9
    if len(word) < 3:
        return None
    return next((i for i, full in enumerate(_MONTHS, 1) if full.startswith(word)), None)


def _dmy(raw: str) -> tuple[int, int | None, int] | None:
    if match := _DMY_RE.match(raw):
        return int(match[1]), int(match[2]), int(match[3])
    if match := _YMD_RE.match(raw):
        return int(match[3]), int(match[2]), int(match[1])
    if match := _D_MON_Y_RE.match(raw):
        return int(match[1]), _month(match[2]), int(match[3])
    if match := _MON_D_Y_RE.match(raw):
        return int(match[2]), _month(match[1]), int(match[3])
    return None


def normalize_date(raw: str) -> str | None:
    """Normalise a written date to DD/MM/YYYY, or None if unparseable or not a real date.

    Accepts day-first numeric dates with /, - or ., ISO YYYY-MM-DD, month names ("12th March
    2025", "12-Mar-2025", "Mar 12, 2025") and a trailing time ("10.30 AM", "14:30 hrs", "T10:30").
    A 2-digit year up to TWO_DIGIT_YEAR_PIVOT is 20YY; a later one is 19YY.
    """
    cleaned = raw.strip()
    parts = _dmy(cleaned) or _dmy(_TIME_RE.sub("", cleaned))
    if parts is None or parts[1] is None:
        return None
    day, month, year = parts
    if year < 100:
        year += 1900 if year > TWO_DIGIT_YEAR_PIVOT else 2000
    try:
        date(year, month, day)
    except ValueError:
        return None
    return f"{day:02d}/{month:02d}/{year:04d}"


def normalize_amount(raw: str) -> str | None:
    """Normalise rupee strings to plain digits, preserving non-zero paise to two decimals."""
    cleaned = raw.strip()
    cleaned = _CURRENCY_PREFIX_RE.sub("", cleaned)
    cleaned = _CURRENCY_SUFFIX_RE.sub("", cleaned)
    cleaned = re.sub(r"[,\s]+", "", cleaned)
    match = _AMOUNT_DIGITS_RE.match(cleaned)
    if not match:
        return None
    whole = match.group(1).lstrip("0") or "0"
    frac = match.group(2)
    if frac is not None:
        paise = frac.ljust(2, "0")
        if paise != "00":
            return f"{whole}.{paise}"
    return whole


def _yesno(raw: str) -> str | None:
    words = re.sub(r"[^\w\s]", " ", raw.casefold()).split()
    if not words:
        return None
    padded = f" {' '.join(words)} "
    if any(f" {phrase} " in padded for phrase in _HEDGES):
        return None
    if any(f" {phrase} " in padded for phrase in _NO_PHRASES):
        return "no"
    # The last answer word wins: "Stamp: no", "Hospital stamp present", "Signed? Yes".
    for i in range(len(words) - 1, -1, -1):
        if words[i] in _NO_WORDS:
            return "no"
        if words[i] in _YES_WORDS:
            return "no" if i and words[i - 1] == "not" else "yes"
    return None


def _names(clause: str, field: str) -> bool:
    return not _FIELD_WORDS[field].isdisjoint(re.sub(r"[^\w\s]", " ", clause.casefold()).split())


def normalize_yesno(raw: str, field: str | None = None) -> str | None:
    """Map a stamp or signature answer to "yes" or "no", or None when it says neither.

    With `field` ("doctor_signature" or "hospital_stamp"), an answer in several clauses ("Signature
    present but stamp missing") is judged on the clause naming that field.
    """
    if field in _FIELD_WORDS:
        clauses = _CLAUSE_SPLIT_RE.split(raw)
        named = [clause for clause in clauses if _names(clause, field)]
        if len(clauses) > 1 and named:
            answer = _yesno(named[0])
            if answer is not None:
                return answer
            # "Signature, yes" keeps its answer in the next clause; but when another field is
            # named too, the rest of the text may be about that field, so say neither.
            others = (name for name in _FIELD_WORDS if name != field)
            if any(_names(clause, other) for other in others for clause in clauses):
                return None
    return _yesno(raw)
