"""Shared date, rupee amount and yes/no normalisation for reader gating and evaluation."""

from __future__ import annotations

import re
from datetime import date

_DATE_RE = re.compile(r"^\s*(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{4})\s*$")
_CURRENCY_PREFIX_RE = re.compile(r"^(?:₹|rs\.?|inr)\s*", re.IGNORECASE)
_CURRENCY_SUFFIX_RE = re.compile(r"(?:\s*(?:₹|rs\.?|inr|/-|only))+$", re.IGNORECASE)
_AMOUNT_DIGITS_RE = re.compile(r"^(\d+)(?:\.(\d{1,2}))?$")

YESNO_FIELDS = frozenset({"hospital_stamp", "doctor_signature"})
_NO_PHRASES = (
    "not signed", "unsigned", "not stamped", "no stamp", "without stamp", "no signature",
    "without signature", "not present",
)  # fmt: skip
_NO_WORDS = frozenset({"no", "n", "not", "absent", "missing", "false"})
_YES_WORDS = frozenset({"yes", "y", "present", "true", "available", "signed", "stamped"})


def normalize_date(raw: str) -> str | None:
    """Normalise D/M/YYYY with /, -, or . separators to DD/MM/YYYY, or None if invalid."""
    match = _DATE_RE.match(raw)
    if not match:
        return None
    day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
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


def normalize_yesno(raw: str) -> str | None:
    """Map a stamp or signature answer to "yes" or "no", or None when it says neither."""
    words = re.sub(r"[^\w\s]", " ", raw.casefold()).split()
    if not words:
        return None
    padded = f" {' '.join(words)} "
    if any(f" {phrase} " in padded for phrase in _NO_PHRASES) or words[0] in _NO_WORDS:
        return "no"
    if words[0] in _YES_WORDS:
        return "yes"
    return None
