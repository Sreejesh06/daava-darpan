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


def check_missing_signature(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag discharge summaries or prescriptions that lack a doctor signature."""
    flags: list[Flag] = []
    for page in readings:
        if page.kind not in (DocKind.DISCHARGE_SUMMARY, DocKind.PRESCRIPTION):
            continue
        text = certain(page.fields.get("doctor_signature"))
        if text is not None and text.strip().lower() == "no":
            flags.append(
                Flag(
                    kind=FlagKind.MISSING_SIGNATURE,
                    group=Group.ASK_HOSPITAL,
                    page_id=page.page_id,
                    field="doctor_signature",
                    evidence=text,
                    reason=(
                        "Doctor signature is missing on this page;"
                        " ask the doctor to sign it before discharge."
                    ),
                )
            )
    return flags
