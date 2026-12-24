"""Date checks across discharge summaries, bills, and prescriptions."""

from __future__ import annotations

import re
from datetime import date, datetime

from ..schema import DocKind, Flag, FlagKind, Group, PageReading, Policy, Status, Value

_DATE_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")

# Closing line of every reason about medical history: the tool asks for accuracy, never removal.
NEVER_REMOVE = "Never ask for true history to be removed."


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


def _readable_text(val: Value | None) -> str | None:
    if val is None or val.status is Status.ABSTAIN or val.text is None:
        return None
    return val.text


def check_date_mismatch(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag disagreeing admission/discharge dates, inverted stays, or pre-policy prescriptions."""
    flags: list[Flag] = []
    summaries = [r for r in readings if r.kind is DocKind.DISCHARGE_SUMMARY]
    bills = [r for r in readings if r.kind is DocKind.BILL]
    prescriptions = [r for r in readings if r.kind is DocKind.PRESCRIPTION]

    summary_dates: dict[str, tuple[date, str]] = {}
    for field_name in ("admission_date", "discharge_date"):
        for summary in summaries:
            raw = _readable_text(summary.fields.get(field_name))
            parsed = parse_date(raw)
            if parsed is not None and raw is not None:
                summary_dates[field_name] = (parsed, raw)
                break

    for bill in bills:
        for field_name in ("admission_date", "discharge_date"):
            if field_name not in summary_dates:
                continue
            raw = _readable_text(bill.fields.get(field_name))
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
        adm_raw = _readable_text(page.fields.get("admission_date"))
        dis_raw = _readable_text(page.fields.get("discharge_date"))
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

    policy_start = parse_date(policy.start_date)
    if policy_start is not None:
        for rx in prescriptions:
            rx_raw = _readable_text(rx.fields.get("prescription_date"))
            rx_date = parse_date(rx_raw)
            if rx_date is not None and rx_raw is not None and rx_date < policy_start:
                flags.append(
                    Flag(
                        kind=FlagKind.DATE_MISMATCH,
                        group=Group.MISMATCH,
                        page_id=rx.page_id,
                        field="prescription_date",
                        evidence=rx_raw,
                        reason=(
                            f"This prescription is dated {rx_raw}, before your policy began."
                            " Keep your proposal form ready if you declared this condition."
                            f" {NEVER_REMOVE}"
                        ),
                    )
                )

    return flags
