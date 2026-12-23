"""Shared date and rupee amount normalisation for reader gating and evaluation."""

from __future__ import annotations

import re
from datetime import date

_DATE_RE = re.compile(r"^\s*(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{4})\s*$")
_CURRENCY_PREFIX_RE = re.compile(r"^(?:₹|rs\.?|inr)\s*", re.IGNORECASE)
_CURRENCY_SUFFIX_RE = re.compile(r"(?:\s*(?:₹|rs\.?|inr|/-|only))+$", re.IGNORECASE)
_AMOUNT_DIGITS_RE = re.compile(r"^(\d+)(?:\.(\d{1,2}))?$")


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
