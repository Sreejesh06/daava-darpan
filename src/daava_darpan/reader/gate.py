"""Dual-read agreement gate that turns raw model outputs into a PageReading."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from ..schema import FIELDS, BillLine, DocKind, PageReading, Status, Value
from .backends import Backend
from .prompts import prompts_for

_DATE_FIELDS = frozenset({"admission_date", "discharge_date", "bill_date", "prescription_date"})
_AMOUNT_FIELDS = frozenset({"total", "room_rent_per_day"})
_YESNO_FIELDS = frozenset({"hospital_stamp", "doctor_signature"})

_DATE_RE = re.compile(r"^\s*(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{4})\s*$")
_CURRENCY_PREFIX_RE = re.compile(r"^(?:₹|rs\.?|inr)\s*", re.IGNORECASE)
_CURRENCY_SUFFIX_RE = re.compile(r"(?:\s*(?:₹|rs\.?|inr|/-|only))+$", re.IGNORECASE)
_AMOUNT_DIGITS_RE = re.compile(r"^(\d+)(?:\.\d{1,2})?$")
_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*")


def _is_readable(raw: str | None) -> bool:
    if raw is None:
        return False
    cleaned = raw.strip()
    return bool(cleaned) and cleaned.casefold() not in {"unreadable", "null"}


def _normalize_text(raw: str) -> str:
    return " ".join(raw.split()).casefold()


def normalize_date(raw: str) -> str | None:
    """Normalise D/M/YYYY, DD-MM-YYYY, or DD.MM.YYYY strings to DD/MM/YYYY."""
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
    """Normalise rupee strings to whole-rupee digits, dropping only trailing paise."""
    cleaned = raw.strip()
    cleaned = _CURRENCY_PREFIX_RE.sub("", cleaned)
    cleaned = _CURRENCY_SUFFIX_RE.sub("", cleaned)
    cleaned = re.sub(r"[,\s]+", "", cleaned)
    match = _AMOUNT_DIGITS_RE.match(cleaned)
    if not match:
        return None
    digits = match.group(1).lstrip("0") or "0"
    return digits


def _normalize_field(field_name: str, raw: str) -> tuple[str, str]:
    """Return (comparison_key, canonical_value) for a readable field value."""
    if field_name in _DATE_FIELDS:
        parsed = normalize_date(raw)
        if parsed is not None:
            return parsed, parsed
    elif field_name in _AMOUNT_FIELDS:
        parsed = normalize_amount(raw)
        if parsed is not None:
            return parsed, parsed
    elif field_name in _YESNO_FIELDS:
        folded = raw.strip().casefold()
        if folded in {"yes", "no"}:
            return folded, folded
    return _normalize_text(raw), raw.strip()


def _coerce_scalar(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return value
    return None


def _parse_json_read(raw: str) -> dict[str, object] | None:
    """Strip markdown fences and parse the first top-level JSON object, or None if invalid."""
    cleaned = _FENCE_RE.sub("", raw)
    start = cleaned.find("{")
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(cleaned, start)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _parse_lines_read(
    raw: str,
    expected_fields: tuple[str, ...],
) -> tuple[dict[str, str], list[str], list[tuple[str, str]]]:
    """Parse plain `key: value`, `history: ...`, and `item: desc | amount` lines."""
    fields: dict[str, str] = {}
    history: list[str] = []
    items: list[tuple[str, str]] = []
    expected = set(expected_fields)

    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("```"):
            continue
        key_part, sep, val_part = stripped.partition(":")
        if not sep:
            continue
        key = key_part.strip().lstrip("-*• ").strip().lower()
        val = val_part.strip()
        if key == "history":
            if _is_readable(val):
                history.append(val)
        elif key == "item":
            desc, pipe, amt = val.rpartition("|")
            if pipe:
                items.append((desc.strip(), amt.strip()))
        elif key in expected:
            fields[key] = val

    return fields, history, items


def _gate_field(field_name: str, raw_a: str | None, raw_b: str | None, page_id: str) -> Value:
    if not _is_readable(raw_a) or not _is_readable(raw_b):
        return Value(text=None, status=Status.ABSTAIN, page_id=page_id, reads=(raw_a, raw_b))
    assert raw_a is not None and raw_b is not None
    norm_a, value_a = _normalize_field(field_name, raw_a)
    norm_b, _ = _normalize_field(field_name, raw_b)
    status = Status.ACCEPT if norm_a == norm_b else Status.REVIEW
    return Value(text=value_a, status=status, page_id=page_id, reads=(raw_a, raw_b))


def _gate_history(a_lines: list[str], b_lines: list[str], page_id: str) -> list[Value]:
    b_remaining = [(_normalize_text(line), line) for line in b_lines if _is_readable(line)]
    gated: list[Value] = []
    for a_line in a_lines:
        if not _is_readable(a_line):
            continue
        norm_a = _normalize_text(a_line)
        match_idx = next(
            (i for i, (norm_b, _) in enumerate(b_remaining) if norm_b == norm_a),
            None,
        )
        if match_idx is not None:
            _, b_line = b_remaining.pop(match_idx)
            gated.append(
                Value(
                    text=a_line.strip(),
                    status=Status.ACCEPT,
                    page_id=page_id,
                    reads=(a_line, b_line),
                )
            )
        else:
            gated.append(
                Value(
                    text=a_line.strip(),
                    status=Status.REVIEW,
                    page_id=page_id,
                    reads=(a_line, None),
                )
            )
    for _, b_line in b_remaining:
        gated.append(
            Value(
                text=b_line.strip(),
                status=Status.REVIEW,
                page_id=page_id,
                reads=(None, b_line),
            )
        )
    return gated


def _gate_bill_lines(
    a_raw_lines: object,
    b_items: list[tuple[str, str]],
    page_id: str,
) -> list[BillLine]:
    if not isinstance(a_raw_lines, list):
        return []
    b_amounts: list[tuple[str, str]] = []
    for _, raw_amt in b_items:
        if not _is_readable(raw_amt):
            continue
        norm_b = normalize_amount(raw_amt) or _normalize_text(raw_amt)
        b_amounts.append((norm_b, raw_amt))

    gated: list[BillLine] = []
    for entry in a_raw_lines:
        if not isinstance(entry, dict):
            continue
        raw_desc = entry.get("description")
        desc = str(raw_desc).strip() if raw_desc is not None else ""
        raw_amt = _coerce_scalar(entry.get("amount"))
        if not desc and not _is_readable(raw_amt):
            continue
        if not _is_readable(raw_amt):
            amount_value = Value(
                text=None,
                status=Status.ABSTAIN,
                page_id=page_id,
                reads=(raw_amt, None),
            )
        else:
            assert raw_amt is not None
            norm_a = normalize_amount(raw_amt)
            key_a = norm_a if norm_a is not None else _normalize_text(raw_amt)
            val_a = norm_a if norm_a is not None else raw_amt.strip()
            match_idx = next(
                (i for i, (key_b, _) in enumerate(b_amounts) if key_b == key_a),
                None,
            )
            if match_idx is not None:
                _, raw_b = b_amounts.pop(match_idx)
                amount_value = Value(
                    text=val_a,
                    status=Status.ACCEPT,
                    page_id=page_id,
                    reads=(raw_amt, raw_b),
                )
            else:
                amount_value = Value(
                    text=val_a,
                    status=Status.REVIEW,
                    page_id=page_id,
                    reads=(raw_amt, None),
                )
        gated.append(BillLine(description=desc, amount=amount_value))
    return gated


class GatedReader:
    """Reader that runs two independent prompts per page and gates every extracted value."""

    def __init__(self, backend: Backend) -> None:
        self._backend = backend

    def read(self, image: Path, kind: DocKind, page_id: str) -> PageReading:
        """Read a page image with two independent prompts and reconcile them into PageReading."""
        prompt_a, prompt_b = prompts_for(kind)
        raw_a = self._backend.generate(image, prompt_a.prompt_id, prompt_a.text)
        raw_b = self._backend.generate(image, prompt_b.prompt_id, prompt_b.text)

        expected = FIELDS[kind]
        parsed_a = _parse_json_read(raw_a)
        b_fields, b_history, b_items = _parse_lines_read(raw_b, expected)

        fields: dict[str, Value] = {}
        for name in expected:
            val_a = _coerce_scalar(parsed_a.get(name)) if parsed_a is not None else None
            val_b = b_fields.get(name)
            fields[name] = _gate_field(name, val_a, val_b, page_id)

        history_lines: list[Value] = []
        if kind is DocKind.DISCHARGE_SUMMARY:
            a_hist_raw = parsed_a.get("history_lines") if parsed_a is not None else None
            a_history = (
                [item for item in a_hist_raw if isinstance(item, str)]
                if isinstance(a_hist_raw, list)
                else []
            )
            history_lines = _gate_history(a_history, b_history, page_id)

        bill_lines: list[BillLine] = []
        if kind is DocKind.BILL and parsed_a is not None:
            bill_lines = _gate_bill_lines(parsed_a.get("bill_lines"), b_items, page_id)

        return PageReading(
            page_id=page_id,
            kind=kind,
            fields=fields,
            history_lines=history_lines,
            bill_lines=bill_lines,
        )
