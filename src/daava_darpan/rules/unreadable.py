"""Checks for unreadable (ABSTAIN) values and uncertain (REVIEW) rule inputs."""

from __future__ import annotations

from ..schema import DocKind, Flag, FlagKind, Group, PageReading, Policy, Status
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


def check_unreadable(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag every ABSTAIN value and every REVIEW value for rule-dependent fields."""
    flags: list[Flag] = []
    for page in readings:
        for field_name, val in page.fields.items():
            label = field_name.replace("_", " ")
            if val.status is Status.ABSTAIN:
                flags.append(
                    Flag(
                        kind=FlagKind.UNREADABLE,
                        group=Group.CANNOT_READ,
                        page_id=page.page_id,
                        field=field_name,
                        evidence=val.text or "(could not read)",
                        reason=(
                            f"Could not read {label} clearly on this page;"
                            " please check the paper by eye."
                        ),
                    )
                )
            elif val.status is Status.REVIEW and field_name in RULE_DEPENDENT_FIELDS:
                flags.append(
                    Flag(
                        kind=FlagKind.UNREADABLE,
                        group=Group.CANNOT_READ,
                        page_id=page.page_id,
                        field=field_name,
                        evidence=val.text or "(two readings disagree)",
                        reason=(f"Two readings disagree for {label} on this page; check by eye."),
                    )
                )

        onset = certain(page.fields.get("onset"))
        if page.kind is DocKind.DISCHARGE_SUMMARY and onset and parse_onset(onset) is None:
            flags.append(
                Flag(
                    kind=FlagKind.UNREADABLE,
                    group=Group.CANNOT_READ,
                    page_id=page.page_id,
                    field="onset",
                    evidence=onset,
                    reason=(
                        "Could not check when this illness began from the written onset;"
                        " please check it by eye."
                    ),
                )
            )

        for line in page.history_lines:
            if line.status is Status.ABSTAIN:
                flags.append(
                    Flag(
                        kind=FlagKind.UNREADABLE,
                        group=Group.CANNOT_READ,
                        page_id=page.page_id,
                        field="history_lines",
                        evidence=line.text or "(could not read)",
                        reason=(
                            "Could not read a past history line clearly on this page;"
                            " please check by eye."
                        ),
                    )
                )
            elif line.status is Status.REVIEW:
                flags.append(
                    Flag(
                        kind=FlagKind.UNREADABLE,
                        group=Group.CANNOT_READ,
                        page_id=page.page_id,
                        field="history_lines",
                        evidence=line.text or "(two readings disagree)",
                        reason="Two readings disagree for a past history line; check by eye.",
                    )
                )

        for bill_line in page.bill_lines:
            if bill_line.amount.status is not Status.ACCEPT:
                flags.append(
                    Flag(
                        kind=FlagKind.UNREADABLE,
                        group=Group.CANNOT_READ,
                        page_id=page.page_id,
                        field="bill_lines",
                        evidence=bill_line.description or "(could not read)",
                        reason=(
                            "Could not read this bill amount for certain; please check it by eye."
                        ),
                    )
                )

    return flags
