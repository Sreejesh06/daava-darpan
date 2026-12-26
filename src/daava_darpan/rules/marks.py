"""Checks for missing hospital stamps and doctor signatures."""

from __future__ import annotations

from ..schema import DocKind, Flag, FlagKind, Group, PageReading, Policy
from .values import certain


def check_missing_stamp(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag discharge summaries or bills that lack a hospital stamp."""
    flags: list[Flag] = []
    for page in readings:
        if page.kind not in (DocKind.DISCHARGE_SUMMARY, DocKind.BILL):
            continue
        text = certain(page.fields.get("hospital_stamp"))
        if text is not None and text.strip().lower() == "no":
            flags.append(
                Flag(
                    kind=FlagKind.MISSING_STAMP,
                    group=Group.ASK_HOSPITAL,
                    page_id=page.page_id,
                    field="hospital_stamp",
                    evidence=text,
                    reason=(
                        "Hospital stamp is missing on this page;"
                        " ask the desk to stamp it before discharge."
                    ),
                )
            )
    return flags


def _signature(page: PageReading) -> str | None:
    text = certain(page.fields.get("doctor_signature"))
    return text.strip().lower() if text is not None else None


def _signature_flag(page: PageReading, reason: str) -> Flag:
    return Flag(
        kind=FlagKind.MISSING_SIGNATURE,
        group=Group.ASK_HOSPITAL,
        page_id=page.page_id,
        field="doctor_signature",
        evidence="no",
        reason=reason,
    )


def check_missing_signature(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag an unsigned discharge summary, or a prescription that lacks a doctor signature.

    A pack's summary pages are one document, signed on its last page: it is flagged once,
    on that page, when no page reads as signed and the last page reads as unsigned.
    """
    flags: list[Flag] = []
    summary = [p for p in readings if p.kind is DocKind.DISCHARGE_SUMMARY]
    if summary and "yes" not in {_signature(p) for p in summary}:
        last = summary[-1]
        if _signature(last) == "no":
            where = "this page" if len(summary) == 1 else "any page of the summary"
            flags.append(
                _signature_flag(
                    last,
                    f"No doctor signature on {where}; ask the doctor to sign it before discharge.",
                )
            )
    for page in readings:
        if page.kind is DocKind.PRESCRIPTION and _signature(page) == "no":
            flags.append(
                _signature_flag(
                    page,
                    "Doctor signature is missing on this prescription;"
                    " ask the doctor to sign it before discharge.",
                )
            )
    return flags
