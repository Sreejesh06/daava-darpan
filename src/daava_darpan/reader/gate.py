"""Dual-read agreement gate that turns raw model outputs into a PageReading."""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Callable
from difflib import SequenceMatcher
from pathlib import Path

from ..normalize import YESNO_FIELDS, normalize_amount, normalize_date, normalize_yesno
from ..schema import FIELDS, BillLine, DocKind, PageReading, Status, Value
from .backends import Backend
from .prompts import (
    BILL_ITEMS_LABEL,
    HISTORY_LABEL,
    KIND_PROMPT,
    LABELS,
    SIGNATURE_PROMPT,
    prompts_for,
)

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
    r"|\bunable to (?:read|see|determine|make out)\b|\bi (?:don'?t|do not) know\b"
    # The model card's own abstention: "The document does not contain the applicant's date of
    # birth. The field is present but blank." Not "Patient does not smoke" or "ECG does not show
    # ischemia": the subject must be the document itself.
    r"|\b(?:document|page|image|photo|summary|bill|form|it)\s+does not"
    r" (?:contain|mention|show|state|include)\b"
    r"|\b(?:is )?not (?:mentioned|stated|given|shown|present|visible|found) (?:in|on) the"
    r" (?:document|page|image|summary|bill|form)\b"
    r"|\bfield is (?:present but )?(?:blank|empty)\b",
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
        "primary diagnosis": "diagnosis",
        "onset": "onset",
        "duration": "onset",
        "duration / onset": "onset",
        "hospital stamp": "hospital_stamp",
        "hospital stamp present": "hospital_stamp",
        "hospital seal": "hospital_stamp",
        "hospital seal / stamp": "hospital_stamp",
        "doctor signature": "doctor_signature",
        "doctor signature present": "doctor_signature",
        "total": "total",
        "grand total": "total",
        "net amount": "total",
        "total amount": "total",
        "bill amount": "total",
        "total bill amount": "total",
        "room rent": "room_rent_per_day",
        "room rent / day": "room_rent_per_day",
        "room days": "room_days",
        HISTORY_LABEL: _HISTORY,
        "history_lines": _HISTORY,
        "past history": _HISTORY,
        BILL_ITEMS_LABEL: _ITEMS,
        "bill_lines": _ITEMS,
        "bill items": _ITEMS,
        "itemized charges": _ITEMS,
        "itemised charges": _ITEMS,
        "line items": _ITEMS,
    }
    return keys | {_canon(alias): target for alias, target in aliases.items()}


_KEYS = _key_map()


def _field_for(key: str) -> str | None:
    return _KEYS.get(_canon(key))


# Serial-number columns ("S.No", "Sr. No.") carry no field and are not worth reporting.
_SERIAL_KEYS = frozenset({"sno", "srno", "slno", "serialno", "serialnumber", "no"})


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


_UNIT_WORDS = {
    "yr": "years", "yrs": "years", "year": "years", "mo": "months", "mos": "months",
    "month": "months", "wk": "weeks", "wks": "weeks", "week": "weeks",
}  # fmt: skip


def _text_key(raw: str) -> str:
    """Comparison key ignoring case, punctuation and spacing, with yrs/mos/wks spelled out."""
    words = re.sub(r"(\d)([a-z])", r"\1 \2", re.sub(r"[^a-z0-9]+", " ", raw.casefold())).split()
    return " ".join(_UNIT_WORDS.get(word, word) for word in words)


def _ratio(key_a: str, key_b: str) -> float:
    return SequenceMatcher(None, key_a, key_b).ratio() if key_a and key_b else 0.0


def _pair(
    n_a: int,
    n_b: int,
    passes: tuple[Callable[[int, int], bool], ...],
    score: Callable[[int, int], float],
) -> list[int | None]:
    """For each read A item, the index of its read B item: each pass takes the best free match."""
    pairs: list[int | None] = [None] * n_a
    free = list(range(n_b))
    for matches in passes:
        for i in range(n_a):
            if pairs[i] is not None:
                continue
            candidates = [j for j in free if matches(i, j)]
            if candidates:
                best = max(candidates, key=lambda j: score(i, j))
                pairs[i] = best
                free.remove(best)
    return pairs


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


# One read parsed into (fields, history lines, bill items as (description, amount)).
_Read = tuple[dict[str, str], list[str], list[tuple[str, str | None]]]


def _parse_lines_read(raw: str, expected_fields: tuple[str, ...]) -> _Read:
    """Parse plain `key: value`, `history: ...`, and `item: desc | amount` lines."""
    fields: dict[str, str] = {}
    history: list[str] = []
    items: list[tuple[str, str | None]] = []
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
        return _gate_parsed(
            lambda raw: normalize_yesno(raw, field=field_name), raw_a, raw_b, page_id
        )
    status = Status.ACCEPT if _text_key(raw_a) == _text_key(raw_b) else Status.REVIEW
    return Value(text=raw_a.strip(), status=status, page_id=page_id, reads=(raw_a, raw_b))


def _gate_signature(raw: str, page_id: str) -> Value:
    """Judge the signature from its own question: one read, accepted only as a plain yes or no."""
    if not _is_readable(raw, short=True):
        return Value(text=None, status=Status.ABSTAIN, page_id=page_id, reads=(raw,))
    answer = normalize_yesno(raw, field="doctor_signature")
    if answer is None:
        return Value(text=raw.strip(), status=Status.REVIEW, page_id=page_id, reads=(raw,))
    return Value(text=answer, status=Status.ACCEPT, page_id=page_id, reads=(raw,))


# Words in the answer to KIND_PROMPT that name each kind of claim paper.
_KIND_WORDS: dict[DocKind, re.Pattern[str]] = {
    DocKind.DISCHARGE_SUMMARY: re.compile(r"\bdischarge\s+summary\b", re.IGNORECASE),
    DocKind.BILL: re.compile(r"\b(?:bill|invoice)\b", re.IGNORECASE),
    DocKind.PRESCRIPTION: re.compile(r"\bprescription\b", re.IGNORECASE),
}


def parse_kind_answer(raw: str) -> DocKind | None:
    """The one kind the answer names; None for "other", no kind, or more than one."""
    named = [kind for kind, words in _KIND_WORDS.items() if words.search(raw)]
    return named[0] if len(named) == 1 else None


def classify_page(backend: Backend, image: Path) -> DocKind | None:
    """Ask the model which claim paper the photo is; None means it is not one we check."""
    return parse_kind_answer(backend.generate(image, KIND_PROMPT.prompt_id, KIND_PROMPT.text))


_HISTORY_RATIO = 0.9


def _gate_history(a_lines: list[str], b_lines: list[str], page_id: str) -> list[Value]:
    """Pair history lines by content: same key first, then near-identical; only the same key
    is ACCEPT, so a near pair ("10 years" vs "18 years") becomes one REVIEW value."""
    a_kept = [line for line in a_lines if _is_readable(line)]
    b_kept = [line for line in b_lines if _is_readable(line)]
    a_keys = [_text_key(line) for line in a_kept]
    b_keys = [_text_key(line) for line in b_kept]

    def score(i: int, j: int) -> float:
        return _ratio(a_keys[i], b_keys[j])

    pairs = _pair(
        len(a_kept),
        len(b_kept),
        (lambda i, j: a_keys[i] == b_keys[j], lambda i, j: score(i, j) >= _HISTORY_RATIO),
        score,
    )
    gated: list[Value] = []
    for i, (a_line, j) in enumerate(zip(a_kept, pairs, strict=True)):
        if j is None:
            reads: tuple[str | None, str | None] = (a_line, None)
            status = Status.REVIEW
        else:
            reads = (a_line, b_kept[j])
            status = Status.ACCEPT if a_keys[i] == b_keys[j] else Status.REVIEW
        gated.append(Value(text=a_line.strip(), status=status, page_id=page_id, reads=reads))
    paired_b = set(pairs)
    for j, b_line in enumerate(b_kept):
        if j not in paired_b:
            gated.append(
                Value(
                    text=b_line.strip(), status=Status.REVIEW, page_id=page_id, reads=(None, b_line)
                )
            )
    return gated


_DESC_KEYS = ("description", "item", "particulars", "service", "name")
# Canonical keys; "Amount (INR)" is the printed column heading next to "Particulars".
_AMOUNT_KEYS = (
    "amount",
    "amountrs",
    "amountinr",
    "amountrupees",
    "charges",
    "charge",
    "total",
    "cost",
)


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
# Below this, two descriptions are different items even when their amounts match.
_AMOUNT_ONLY_RATIO = 0.3


def _amount_key(raw_amt: str | None) -> str | None:
    return normalize_amount(raw_amt) if _is_readable(raw_amt, short=True) else None


def _pair_bill_lines(
    a_items: list[tuple[str, str | None]],
    b_items: list[tuple[str, str | None]],
) -> list[int | None]:
    """For each read A line, the index of its read B line, matched by content not position.

    Passes: same amount and similar description, then similar description, then same amount
    with a loosely similar or missing description. Description comes before amount alone so two
    lines whose amounts the reads swap stay apart.
    """
    a_keys = [(_text_key(d), _amount_key(amt)) for d, amt in a_items]
    b_keys = [(_text_key(d), _amount_key(amt)) for d, amt in b_items]

    def ratio(i: int, j: int) -> float:
        return _ratio(a_keys[i][0], b_keys[j][0])

    def same_amount(i: int, j: int) -> bool:
        return a_keys[i][1] is not None and a_keys[i][1] == b_keys[j][1]

    def loosely_same(i: int, j: int) -> bool:
        return not a_keys[i][0] or not b_keys[j][0] or ratio(i, j) >= _AMOUNT_ONLY_RATIO

    passes: tuple[Callable[[int, int], bool], ...] = (
        lambda i, j: same_amount(i, j) and ratio(i, j) >= _PAIR_RATIO,
        lambda i, j: ratio(i, j) >= _PAIR_RATIO,
        lambda i, j: same_amount(i, j) and loosely_same(i, j),
    )
    return _pair(len(a_items), len(b_items), passes, ratio)


def _gate_bill_lines(
    a_items: list[tuple[str, str | None]],
    b_items: list[tuple[str, str | None]],
    page_id: str,
) -> list[BillLine]:
    clean_b = [(d, amt) for d, amt in b_items if d or _is_readable(amt, short=True)]
    pairs = _pair_bill_lines(a_items, clean_b)

    gated: list[BillLine] = []
    for (desc_a, raw_a), j in zip(a_items, pairs, strict=True):
        if j is None:
            amount_value = _single_read_amount(raw_a, (raw_a, None), page_id)
            gated.append(BillLine(desc_a, amount_value, description_status=Status.REVIEW))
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
            assert raw_a is not None and raw_b is not None
            amount_value = _gate_parsed(normalize_amount, raw_a, raw_b, page_id)
        key_a, key_b = _text_key(desc_a), _text_key(desc_b)
        # Lines paired on amount alone may be two different items; never accept that amount.
        disagree = key_a != key_b and _ratio(key_a, key_b) < _PAIR_RATIO
        if disagree and amount_value.status is Status.ACCEPT:
            amount_value = dataclasses.replace(amount_value, status=Status.REVIEW)
        desc_status = Status.ACCEPT if key_a == key_b else Status.REVIEW
        gated.append(BillLine(desc_a or desc_b, amount_value, description_status=desc_status))
    paired_b = set(pairs)
    for j, (desc_b, raw_b) in enumerate(clean_b):
        if j not in paired_b:
            amount_value = _single_read_amount(raw_b, (None, raw_b), page_id)
            gated.append(BillLine(desc_b, amount_value, description_status=Status.REVIEW))
    return gated


def _parse_json_fields(
    raw: str, expected_fields: tuple[str, ...], unmapped: set[str] | None = None
) -> _Read:
    """Parse the JSON read into the same shape as the line read.

    Top-level keys that name no field, other than serial numbers, are added to `unmapped`.
    """
    by_field: dict[str, object] = {}
    for key, value in (_parse_json_read(raw) or {}).items():
        field = _field_for(str(key))
        if field is None and unmapped is not None and _canon(str(key)) not in _SERIAL_KEYS:
            unmapped.add(str(key))
        if field is not None and field not in by_field:
            by_field[field] = value
    fields: dict[str, str] = {}
    for name in expected_fields:
        scalar = _coerce_scalar(by_field.get(name))
        if scalar is not None:
            fields[name] = scalar
    hist_raw = by_field.get(_HISTORY)
    if isinstance(hist_raw, str):  # some reads give the history as one string, not a list
        hist_raw = hist_raw.splitlines()
    history = (
        [h for h in hist_raw if isinstance(h, str) and h.strip()]
        if isinstance(hist_raw, list)
        else []
    )
    return fields, history, _extract_a_bill_lines(by_field.get(_ITEMS))


_READ_CHOICES = ("ab", "a", "b")


class GatedReader:
    """Reader that runs two independent prompts per page and gates every extracted value.

    Pages with a doctor's signature get a third call, a question about the signature alone, whose
    answer replaces the two reads' value for that field.

    `reads="a"` or `"b"` asks only that prompt and gates the read against itself, to measure
    what the second read adds. `unmapped_keys` collects the read A keys, over every page read,
    that map to no field.
    """

    def __init__(self, backend: Backend, reads: str = "ab") -> None:
        if reads not in _READ_CHOICES:
            raise ValueError(f"reads must be one of {', '.join(_READ_CHOICES)}, got {reads!r}")
        self._backend = backend
        self._reads = reads
        self.unmapped_keys: set[str] = set()

    def read(self, image: Path, kind: DocKind, page_id: str) -> PageReading:
        """Read a page image with the chosen prompts and reconcile them into PageReading."""
        prompt_a, prompt_b = prompts_for(kind)
        expected = FIELDS[kind]
        parsed: dict[str, _Read] = {}
        if "a" in self._reads:
            raw_a = self._backend.generate(image, prompt_a.prompt_id, prompt_a.text)
            parsed["a"] = _parse_json_fields(raw_a, expected, self.unmapped_keys)
        if "b" in self._reads:
            raw_b = self._backend.generate(image, prompt_b.prompt_id, prompt_b.text)
            parsed["b"] = _parse_lines_read(raw_b, expected)
        fields_a, history_a, items_a = parsed[self._reads[0]]
        fields_b, history_b, items_b = parsed[self._reads[-1]]

        fields = {
            name: _gate_field(name, fields_a.get(name), fields_b.get(name), page_id)
            for name in expected
        }
        if "doctor_signature" in expected:
            raw = self._backend.generate(image, SIGNATURE_PROMPT.prompt_id, SIGNATURE_PROMPT.text)
            fields["doctor_signature"] = _gate_signature(raw, page_id)
        history_lines: list[Value] = []
        if kind is DocKind.DISCHARGE_SUMMARY:
            history_lines = _gate_history(history_a, history_b, page_id)
        bill_lines: list[BillLine] = []
        if kind is DocKind.BILL:
            bill_lines = _gate_bill_lines(items_a, items_b, page_id)

        return PageReading(
            page_id=page_id,
            kind=kind,
            fields=fields,
            history_lines=history_lines,
            bill_lines=bill_lines,
        )
