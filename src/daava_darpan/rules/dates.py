"""Date checks across discharge summaries, bills, and prescriptions."""

from __future__ import annotations

import calendar
import re
from datetime import date, datetime

from ..schema import DocKind, Flag, FlagKind, Group, PageReading, Policy
from .values import certain

_DATE_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")


def parse_date(text: str | None) -> date | None:
    """Parse a DD/MM/YYYY string into a date, returning None if invalid."""
    if not text:
        return None
    cleaned = text.strip()
    if not _DATE_RE.match(cleaned):
        return None
    try:
        return datetime.strptime(cleaned, "%d/%m/%Y").date()
    except ValueError:
        return None


def add_months(d: date, months: int) -> date:
    """Move by calendar months, clamping the day to the month's length (31 Jan + 1 = 28/29 Feb)."""
    years, month0 = divmod(d.month - 1 + months, 12)
    year = d.year + years
    return date(year, month0 + 1, min(d.day, calendar.monthrange(year, month0 + 1)[1]))


def months_between(start: date, end: date) -> int:
    """Whole calendar months from start to end."""
    months = (end.year - start.year) * 12 + end.month - start.month
    return months - 1 if add_months(start, months) > end else months


def cover_start(policy: Policy) -> date | None:
    """First day of continuous cover: first inception (ported cover included), else start date."""
    return parse_date(policy.first_inception_date or policy.start_date)


def check_date_mismatch(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag admission/discharge dates that disagree across pages, or inverted stays."""
    flags: list[Flag] = []
    summaries = [r for r in readings if r.kind is DocKind.DISCHARGE_SUMMARY]
    bills = [r for r in readings if r.kind is DocKind.BILL]

    summary_dates: dict[str, tuple[date, str]] = {}
    for field_name in ("admission_date", "discharge_date"):
        for summary in summaries:
            raw = certain(summary.fields.get(field_name))
            parsed = parse_date(raw)
            if parsed is not None and raw is not None:
                summary_dates[field_name] = (parsed, raw)
                break

    for bill in bills:
        for field_name in ("admission_date", "discharge_date"):
            if field_name not in summary_dates:
                continue
            raw = certain(bill.fields.get(field_name))
            bill_date = parse_date(raw)
            if bill_date is None or raw is None:
                continue
            summary_date, summary_raw = summary_dates[field_name]
            if bill_date != summary_date:
                label = "Admission date" if field_name == "admission_date" else "Discharge date"
                flags.append(
                    Flag(
                        kind=FlagKind.DATE_MISMATCH,
                        group=Group.MISMATCH,
                        page_id=bill.page_id,
                        field=field_name,
                        evidence=f"{raw} vs {summary_raw}",
                        reason=(
                            f"{label} on the bill does not match the discharge summary;"
                            " ask billing to correct it."
                        ),
                    )
                )

    for page in readings:
        adm_raw = certain(page.fields.get("admission_date"))
        dis_raw = certain(page.fields.get("discharge_date"))
        adm_date = parse_date(adm_raw)
        dis_date = parse_date(dis_raw)
        if adm_date is not None and dis_date is not None and dis_date < adm_date:
            flags.append(
                Flag(
                    kind=FlagKind.DATE_MISMATCH,
                    group=Group.MISMATCH,
                    page_id=page.page_id,
                    field="discharge_date",
                    evidence=f"{dis_raw} before {adm_raw}",
                    reason=(
                        "Discharge date is earlier than admission date;"
                        " ask the hospital to fix the dates."
                    ),
                )
            )

    return flags


INITIAL_WAIT_DAYS = 30
_ACCIDENT_RE = re.compile(
    r"\b(?:accident|rta|injur\w*|fall|fell|trauma|fracture|burn|bite)\b", re.I
)


def _summary_date(readings: list[PageReading], field_name: str) -> tuple[PageReading, date, str]:
    for page in readings:
        if page.kind is not DocKind.DISCHARGE_SUMMARY:
            continue
        raw = certain(page.fields.get(field_name))
        parsed = parse_date(raw)
        if parsed is not None and raw is not None:
            return page, parsed, raw
    raise LookupError(field_name)


def check_initial_wait(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag an illness admission in the first 30 days of cover (standard exclusion Excl03)."""
    start = cover_start(policy)
    try:
        page, admitted, raw = _summary_date(readings, "admission_date")
    except LookupError:
        return []
    if start is None or not 0 <= (admitted - start).days < INITIAL_WAIT_DAYS:
        return []
    diagnosis = certain(page.fields.get("diagnosis")) or ""
    if _ACCIDENT_RE.search(diagnosis):
        return []
    return [
        Flag(
            kind=FlagKind.INITIAL_WAIT,
            group=Group.ASK_HOSPITAL,
            page_id=page.page_id,
            field="admission_date",
            evidence=f"admitted {raw}, cover from {start:%d/%m/%Y}",
            reason=(
                "Admission is within the first 30 days of cover, when policies pay only for"
                " accidents (standard exclusion Excl03). If this was an accident, ask the doctor"
                " to write so in the summary."
            ),
        )
    ]


def check_short_stay(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag a discharge on the day of admission: claims usually need 24 hours in hospital."""
    try:
        page, admitted, adm_raw = _summary_date(readings, "admission_date")
        _, discharged, dis_raw = _summary_date(readings, "discharge_date")
    except LookupError:
        return []
    if discharged != admitted:
        return []
    return [
        Flag(
            kind=FlagKind.SHORT_STAY,
            group=Group.ASK_HOSPITAL,
            page_id=page.page_id,
            field="discharge_date",
            evidence=f"admitted and discharged {dis_raw}",
            reason=(
                "Admitted and discharged the same day. Unless this is a listed day-care"
                " procedure, claims need 24 hours in hospital; ask the doctor to record the"
                " times and why admission was needed."
            ),
        )
    ]
