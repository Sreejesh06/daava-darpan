"""Checks for missing hospital stamps and doctor signatures."""

from __future__ import annotations

from ..schema import DocKind, Flag, FlagKind, Group, PageReading, Policy, Status


def check_missing_stamp(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag discharge summaries or bills that lack a hospital stamp."""
    flags: list[Flag] = []
    for page in readings:
        if page.kind not in (DocKind.DISCHARGE_SUMMARY, DocKind.BILL):
            continue
        val = page.fields.get("hospital_stamp")
        if val is None or val.status is Status.ABSTAIN or val.text is None:
            continue
        if val.text.strip().lower() == "no":
            flags.append(
                Flag(
                    kind=FlagKind.MISSING_STAMP,
                    group=Group.ASK_HOSPITAL,
                    page_id=page.page_id,
                    field="hospital_stamp",
                    evidence=val.text,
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
        val = page.fields.get("doctor_signature")
        if val is None or val.status is Status.ABSTAIN or val.text is None:
            continue
        if val.text.strip().lower() == "no":
            flags.append(
                Flag(
                    kind=FlagKind.MISSING_SIGNATURE,
                    group=Group.ASK_HOSPITAL,
                    page_id=page.page_id,
                    field="doctor_signature",
                    evidence=val.text,
                    reason=(
                        "Doctor signature is missing on this page;"
                        " ask the doctor to sign it before discharge."
                    ),
                )
            )
    return flags
