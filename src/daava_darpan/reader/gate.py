"""Dual-read agreement gate that turns raw model outputs into a PageReading."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from difflib import SequenceMatcher
from pathlib import Path

from ..normalize import YESNO_FIELDS, normalize_amount, normalize_date, normalize_yesno
from ..schema import FIELDS, BillLine, DocKind, PageReading, Status, Value
from .backends import Backend
from .prompts import BILL_ITEMS_LABEL, HISTORY_LABEL, LABELS, prompts_for

_DATE_FIELDS = frozenset({"admission_date", "discharge_date", "bill_date", "prescription_date"})
_AMOUNT_FIELDS = frozenset({"total", "room_rent_per_day"})
_SHORT_FIELDS = _DATE_FIELDS | _AMOUNT_FIELDS | YESNO_FIELDS

_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*")

# Ways the model says it cannot read or find a value (Patram 1.5 can abstain in words).
_NOT_READ = frozenset(
    {
        "unreadable", "null", "none", "n/a", "na", "-", "--", "not available", "not mentioned",
        "not found", "not given", "not legible", "illegible", "unclear", "i don't know",
        "i dont know", "i do not know",
    }
)  # fmt: skip
_TAG_RE = re.compile(r"<\s*[a-z][a-z _-]*>", re.IGNORECASE)
_ABSTAIN_RE = re.compile(
    r"\b(?:can'?t|cannot|can not|could not|couldn'?t) (?:read|see|make out)"
    r"|\btoo (?:blurred|blurry|faded|dark)\b|\bnot (?:legible|readable)\b"
    r"|\b(?:writing|handwriting|text|image|photo|page|print)\b[^.]{0,20}\b(?:not clear|unclear)\b"
    r"|\bunable to (?:read|see|determine|make out)\b|\bi (?:don'?t|do not) know\b",
    re.IGNORECASE,
)
# "Not clear" is ordinary clinical wording ("etiology not clear"), so only short fields drop it.
_SHORT_ABSTAIN_RE = re.compile(r"\b(?:not clear|unclear)\b", re.IGNORECASE)
# Dates, amounts and yes/no answers are short; a long sentence there is the model explaining.
_MAX_SHORT_WORDS = 12
_HISTORY = "history"
_ITEMS = "items"


def _canon(key: str) -> str:
    """Letters and digits only, lower-case: "Admission Date" and "admission_date" match."""
    return re.sub(r"[^a-z0-9]", "", key.casefold())


def _key_map() -> dict[str, str]:
    keys = {_canon(name): name for name in LABELS} | {_canon(lab): n for n, lab in LABELS.items()}
    aliases = {
        "date of admission": "admission_date",
        "date of discharge": "discharge_date",
        "final diagnosis": "diagnosis",
        "onset": "onset",
        "duration": "onset",
        "hospital stamp": "hospital_stamp",
        "hospital stamp present": "hospital_stamp",
        "doctor signature": "doctor_signature",
        "doctor signature present": "doctor_signature",
        "total": "total",
        "grand total": "total",
        "net amount": "total",
        "room rent": "room_rent_per_day",
        "room days": "room_days",
        HISTORY_LABEL: _HISTORY,
        "history_lines": _HISTORY,
        "past history": _HISTORY,
        BILL_ITEMS_LABEL: _ITEMS,
        "bill_lines": _ITEMS,
        "bill items": _ITEMS,
    }
    return keys | {_canon(alias): target for alias, target in aliases.items()}


_KEYS = _key_map()


def _field_for(key: str) -> str | None:
    return _KEYS.get(_canon(key))


def _is_readable(raw: str | None, short: bool = False) -> bool:
    """False for empty values and the ways a model says it could not read one."""
    if raw is None:
        return False
    cleaned = raw.replace("\u2019", "'").strip().rstrip(".").strip()
    if not cleaned or cleaned.casefold() in _NOT_READ:
        return False
    if _TAG_RE.search(cleaned) or _ABSTAIN_RE.search(cleaned):
        return False
    if short and _SHORT_ABSTAIN_RE.search(cleaned):
        return False
    return not (short and len(cleaned.split()) > _MAX_SHORT_WORDS)


def _normalize_text(raw: str) -> str:
    return " ".join(raw.split()).casefold()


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
        field = _field_for(key)
        if key == "history":
            if _is_readable(val):
                history.append(val)
        elif key == "item":
            desc, pipe, amt = val.rpartition("|")
            if pipe:
                items.append((desc.strip(), amt.strip()))
        elif field in expected:
            fields[field] = val

    return fields, history, items


def _gate_parsed(
    normalizer: Callable[[str], str | None],
    raw_a: str,
    raw_b: str,
    page_id: str,
) -> Value:
    """Gate two readable date, amount or yes/no strings; never ACCEPT if either fails to parse."""
    parsed_a = normalizer(raw_a)
    parsed_b = normalizer(raw_b)
    if parsed_a is None or parsed_b is None:
        return Value(
            text=raw_a.strip(),
            status=Status.REVIEW,
            page_id=page_id,
            reads=(raw_a, raw_b),
        )
    status = Status.ACCEPT if parsed_a == parsed_b else Status.REVIEW
    return Value(text=parsed_a, status=status, page_id=page_id, reads=(raw_a, raw_b))


def _gate_field(field_name: str, raw_a: str | None, raw_b: str | None, page_id: str) -> Value:
    short = field_name in _SHORT_FIELDS
    if not _is_readable(raw_a, short) or not _is_readable(raw_b, short):
        return Value(text=None, status=Status.ABSTAIN, page_id=page_id, reads=(raw_a, raw_b))
    assert raw_a is not None and raw_b is not None
    if field_name in _DATE_FIELDS:
        return _gate_parsed(normalize_date, raw_a, raw_b, page_id)
    if field_name in _AMOUNT_FIELDS:
        return _gate_parsed(normalize_amount, raw_a, raw_b, page_id)
    if field_name in YESNO_FIELDS:
        return _gate_parsed(normalize_yesno, raw_a, raw_b, page_id)
    status = Status.ACCEPT if _normalize_text(raw_a) == _normalize_text(raw_b) else Status.REVIEW
    return Value(text=raw_a.strip(), status=status, page_id=page_id, reads=(raw_a, raw_b))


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


_DESC_KEYS = ("description", "item", "particulars", "service", "name")
_AMOUNT_KEYS = ("amount", "amountrs", "charges", "charge", "total", "cost")


def _extract_a_bill_lines(a_raw_lines: object) -> list[tuple[str, str | None]]:
    if not isinstance(a_raw_lines, list):
        return []
    items: list[tuple[str, str | None]] = []
    for entry in a_raw_lines:
        if not isinstance(entry, dict):
            continue
        by_canon = {_canon(str(k)): v for k, v in entry.items()}
        raw_desc = next((by_canon[k] for k in _DESC_KEYS if k in by_canon), None)
        desc = str(raw_desc).strip() if raw_desc is not None else ""
        raw_amt = _coerce_scalar(next((by_canon[k] for k in _AMOUNT_KEYS if k in by_canon), None))
        if not desc and not _is_readable(raw_amt, short=True):
            continue
        items.append((desc, raw_amt))
    return items


def _single_read_amount(
    raw_amt: str | None,
    reads: tuple[str | None, str | None],
    page_id: str,
) -> Value:
    if not _is_readable(raw_amt, short=True):
        return Value(text=None, status=Status.ABSTAIN, page_id=page_id, reads=reads)
    assert raw_amt is not None
    parsed = normalize_amount(raw_amt)
    text = parsed if parsed is not None else raw_amt.strip()
    return Value(text=text, status=Status.REVIEW, page_id=page_id, reads=reads)


_PAIR_RATIO = 0.6


def _desc_key(desc: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", desc.casefold()).split())


def _amount_key(raw_amt: str | None) -> str | None:
    return normalize_amount(raw_amt) if _is_readable(raw_amt, short=True) else None


def _pair_bill_lines(
    a_items: list[tuple[str, str | None]],
    b_items: list[tuple[str, str]],
) -> list[int | None]:
    """For each read A line, the index of its read B line, matched by content not position.

    Passes: same amount and similar description, then similar description, then same amount.
    Description comes before amount alone so two lines whose amounts the reads swap stay apart.
    """
    a_keys = [(_desc_key(d), _amount_key(amt)) for d, amt in a_items]
    b_keys = [(_desc_key(d), _amount_key(amt)) for d, amt in b_items]

    def ratio(i: int, j: int) -> float:
        desc_a, desc_b = a_keys[i][0], b_keys[j][0]
        return SequenceMatcher(None, desc_a, desc_b).ratio() if desc_a and desc_b else 0.0

    def same_amount(i: int, j: int) -> bool:
        return a_keys[i][1] is not None and a_keys[i][1] == b_keys[j][1]

    passes: tuple[Callable[[int, int], bool], ...] = (
        lambda i, j: same_amount(i, j) and ratio(i, j) >= _PAIR_RATIO,
        lambda i, j: ratio(i, j) >= _PAIR_RATIO,
        same_amount,
    )
    pairs: list[int | None] = [None] * len(a_items)
    free = list(range(len(b_items)))
    for matches in passes:
        for i in range(len(a_items)):
            if pairs[i] is not None:
                continue
            candidates = [j for j in free if matches(i, j)]
            if candidates:
                best = max(candidates, key=lambda j: ratio(i, j))
                pairs[i] = best
                free.remove(best)
    return pairs


def _gate_bill_lines(
    a_raw_lines: object,
    b_items: list[tuple[str, str]],
    page_id: str,
) -> list[BillLine]:
    a_items = _extract_a_bill_lines(a_raw_lines)
    clean_b = [(d, amt) for d, amt in b_items if d or _is_readable(amt, short=True)]
    pairs = _pair_bill_lines(a_items, clean_b)

    gated: list[BillLine] = []
    for (desc_a, raw_a), j in zip(a_items, pairs, strict=True):
        if j is None:
            amount_value = _single_read_amount(raw_a, (raw_a, None), page_id)
            gated.append(BillLine(description=desc_a, amount=amount_value))
            continue
        desc_b, raw_b = clean_b[j]
        if not _is_readable(raw_a, short=True) or not _is_readable(raw_b, short=True):
            amount_value = Value(
                text=None,
                status=Status.ABSTAIN,
                page_id=page_id,
                reads=(raw_a, raw_b),
            )
        else:
            assert raw_a is not None
            amount_value = _gate_parsed(normalize_amount, raw_a, raw_b, page_id)
        gated.append(BillLine(description=desc_a or desc_b, amount=amount_value))
    paired_b = set(pairs)
    for j, (desc_b, raw_b) in enumerate(clean_b):
        if j not in paired_b:
            amount_value = _single_read_amount(raw_b, (None, raw_b), page_id)
            gated.append(BillLine(description=desc_b, amount=amount_value))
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
        a_by_field: dict[str, object] = {}
        for key, value in (parsed_a or {}).items():
            field = _field_for(str(key))
            if field is not None and field not in a_by_field:
                a_by_field[field] = value
        b_fields, b_history, b_items = _parse_lines_read(raw_b, expected)

        fields: dict[str, Value] = {}
        for name in expected:
            val_a = _coerce_scalar(a_by_field.get(name))
            val_b = b_fields.get(name)
            fields[name] = _gate_field(name, val_a, val_b, page_id)

        history_lines: list[Value] = []
        if kind is DocKind.DISCHARGE_SUMMARY:
            a_hist_raw = a_by_field.get(_HISTORY)
            a_history = (
                [item for item in a_hist_raw if isinstance(item, str)]
                if isinstance(a_hist_raw, list)
                else []
            )
            history_lines = _gate_history(a_history, b_history, page_id)

        bill_lines: list[BillLine] = []
        if kind is DocKind.BILL:
            a_bill_raw = a_by_field.get(_ITEMS)
            bill_lines = _gate_bill_lines(a_bill_raw, b_items, page_id)

        return PageReading(
            page_id=page_id,
            kind=kind,
            fields=fields,
            history_lines=history_lines,
            bill_lines=bill_lines,
        )
