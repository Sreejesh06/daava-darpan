"""Checks for unreadable (ABSTAIN) values and uncertain (REVIEW) rule inputs."""

from __future__ import annotations

from ..schema import DocKind, Flag, FlagKind, Group, PageReading, Policy, Status, Value
from .bill import bill_runs
from .history import parse_onset
from .values import certain

RULE_DEPENDENT_FIELDS: frozenset[str] = frozenset(
    {
        "admission_date",
        "discharge_date",
        "onset",
        "total",
        "room_rent_per_day",
        "hospital_stamp",
        "doctor_signature",
        "prescription_date",
    }
)
# From this many uncertain values on one page, one "retake the photo" card replaces them all.
BLURRY_PAGE_ITEMS = 3

# Names a family would use, in the order a blurry-page card lists them.
LABELS: dict[str, str] = {
    "history_lines": "a past-history line",
    "total": "bill total",
    "admission_date": "admission date",
    "discharge_date": "discharge date",
    "onset": "when the illness began",
    "prescription_date": "prescription date",
    "room_rent_per_day": "room rent per day",
    "hospital_stamp": "hospital stamp",
    "doctor_signature": "doctor's signature",
    "bill_lines": "a bill line",
    "room_days": "number of room days",
    "bill_date": "bill date",
    "diagnosis": "diagnosis",
    "patient_name": "patient name",
}
_DOC_NAMES = {
    DocKind.DISCHARGE_SUMMARY: "discharge summary",
    DocKind.BILL: "bill",
    DocKind.PRESCRIPTION: "prescription",
}
_HISTORY_MATTERS = "It can affect whether this claim is paid. Check it on the paper."


def _label(field_name: str) -> str:
    return LABELS.get(field_name, field_name.replace("_", " "))


def _reads(val: Value) -> list[str]:
    """Distinct non-empty reads behind a value, falling back to its text."""
    seen: list[str] = []
    for read in val.reads or (val.text,):
        text = (read or "").strip()
        if text and text not in seen:
            seen.append(text)
    return seen


def _flag(page: PageReading, field_name: str, evidence: str, reason: str) -> Flag:
    return Flag(
        kind=FlagKind.UNREADABLE,
        group=Group.CANNOT_READ,
        page_id=page.page_id,
        field=field_name,
        evidence=evidence,
        reason=reason,
    )


def _field_flag(page: PageReading, field_name: str, val: Value) -> Flag | None:
    label = _label(field_name)
    if val.status is Status.ABSTAIN:
        reason = f"We could not read the {label} on this page. Look at the paper and confirm it."
        return _flag(page, field_name, "(could not read)", reason)
    if val.status is Status.REVIEW and field_name in RULE_DEPENDENT_FIELDS:
        reads = _reads(val)
        seen = f"read the {label} as {' or '.join(reads)}"
        if len(reads) < 2:
            seen = f"could not read the {label} for certain"
        reason = f"We {seen}. Look at the paper and confirm the right value."
        return _flag(page, field_name, " or ".join(reads) or "(could not read)", reason)
    return None


def _history_flag(page: PageReading, line: Value) -> Flag | None:
    if line.status is Status.ACCEPT:
        return None
    reads = _reads(line)
    certainty = "" if line.status is Status.ABSTAIN else " for certain"
    reason = f"A past-history line could not be read{certainty}. {_HISTORY_MATTERS}"
    return _flag(page, "history_lines", " or ".join(reads) or "(could not read)", reason)


def _bill_line_flag(
    page: PageReading, description: str, line_status: Status, amount: Value
) -> Flag | None:
    if amount.status is not Status.ACCEPT:
        reads = " or ".join(_reads(amount)) or "(could not read)"
        reason = (
            "A bill amount could not be read for certain, so the bill math could not be fully"
            " checked. Look at the paper and confirm it."
        )
        return _flag(page, "bill_lines", f"{description or '(no name)'}: {reads}", reason)
    if line_status is not Status.ACCEPT:
        reason = "A bill item name could not be read for certain. Look at the paper and confirm it."
        return _flag(page, "bill_lines", description or "(could not read)", reason)
    return None


def _not_on_this_page(readings: list[PageReading]) -> set[tuple[str, str]]:
    """(page_id, field) pairs whose abstention on a multi-page bill is not worth asking about.

    A long bill prints its header on the first page and its total on the last, so a value missing
    from one page is expected when another page of the same bill has it. A value missing from
    every page is asked about once, on the first page; a total is not asked about on the pages
    before the one that shows it.
    """
    skip: set[tuple[str, str]] = set()
    for run in bill_runs(readings):
        if len(run) < 2:
            continue
        for name in {name for page in run for name in page.fields}:
            missing = [
                page
                for page in run
                if page.fields.get(name) is not None and page.fields[name].status is Status.ABSTAIN
            ]
            if name == "total" and run[-1].fields.get("total") is not None:
                closed = run[-1].fields["total"].status is not Status.ABSTAIN
                if closed:
                    skip.update((page.page_id, name) for page in missing)
                    continue
            read = any(
                page.fields.get(name) is not None and page.fields[name].status is Status.ACCEPT
                for page in run
            )
            keep = [] if read else missing[:1]
            skip.update((page.page_id, name) for page in missing if page not in keep)
    return skip


def _page_items(page: PageReading, skip: set[tuple[str, str]] = frozenset()) -> list[Flag]:
    items = [
        _field_flag(page, name, val)
        for name, val in page.fields.items()
        if (page.page_id, name) not in skip
    ]
    items += [_history_flag(page, line) for line in page.history_lines]
    items += [
        _bill_line_flag(page, line.description, line.description_status, line.amount)
        for line in page.bill_lines
    ]
    return [item for item in items if item is not None]


def _blurry_page(page: PageReading, number: int, items: list[Flag]) -> Flag:
    order = list(LABELS)
    fields = sorted({f.field for f in items}, key=lambda f: order.index(f) if f in order else 99)
    top = " and ".join(_label(f) for f in fields[:2])
    reason = (
        f"Page {number} ({_DOC_NAMES[page.kind]}) is too blurry: {len(items)} items could not"
        f" be checked, including {top}. Retake the photo flat, in daylight, with the whole page"
        " in frame, then check again."
    )
    return _flag(page, "page", ", ".join(_label(f) for f in fields), reason)


def check_unreadable(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Ask for a check of every value a rule could not use; one card for a blurry page."""
    flags: list[Flag] = []
    skip = _not_on_this_page(readings)
    for number, page in enumerate(readings, start=1):
        items = _page_items(page, skip)
        if len(items) >= BLURRY_PAGE_ITEMS:
            flags.append(_blurry_page(page, number, items))
        else:
            flags.extend(items)

        onset = certain(page.fields.get("onset"))
        if page.kind is DocKind.DISCHARGE_SUMMARY and onset and parse_onset(onset) is None:
            flags.append(
                _flag(
                    page,
                    "onset",
                    onset,
                    f"We could not tell when this illness began from '{onset}'. {_HISTORY_MATTERS}",
                )
            )
    return flags
