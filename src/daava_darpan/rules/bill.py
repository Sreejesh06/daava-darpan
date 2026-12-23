"""Bill math, room rent limit, and investigation-only admission checks."""

from __future__ import annotations

import re

from ..schema import DocKind, Flag, FlagKind, Group, PageReading, Policy, Status

_AMOUNT_RE = re.compile(r"^(\d+)(?:\.(\d{2}))?$")

# Word boundaries prevent short tokens like "ct" or "ot" from matching inside longer words.
_DIAGNOSTIC_OR_STAY_RE = re.compile(
    r"\b(?:labs?|tests?|function\s+tests?|x[\s\-]?rays?|mri|ct|scans?|ultrasounds?|usg|"
    r"ecg|echo|investigations?|pathology|radiology|blood|cbc|count|panels?|profiles?|"
    r"diagnostics?|lft|kft|rft|cultures?|biops(?:y|ies)|urine|sugar|hba1c|thyroid|lipid|"
    r"angiograms?|angiography|endoscopy|rooms?|beds?|nursing|consultations?|visits?|"
    r"registration)\b",
    re.IGNORECASE,
)
_TREATMENT_RE = re.compile(
    r"\b(?:surger(?:y|ies)|procedures?|ot|operations?|pharmacy|medicines?|drugs?|"
    r"injections?|implants?|therap(?:y|ies)|dialysis|chemotherapy|icu|transfusions?|angioplasty|ptca|stents?)\b",
    re.IGNORECASE,
)


def _clause_id(policy: Policy, topic: str) -> str | None:
    clause = policy.clauses.get(topic)
    return clause.clause_id if clause is not None else None


def _paise(text: str | None) -> int | None:
    """Amount in paise from the reader's normalised form ("1200" or "1200.50")."""
    match = _AMOUNT_RE.match(text.strip()) if text else None
    if match is None:
        return None
    return int(match.group(1)) * 100 + int(match.group(2) or 0)


def _rupees(paise: int) -> str:
    return f"{paise // 100}" if paise % 100 == 0 else f"{paise // 100}.{paise % 100:02d}"


def check_bill_total(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag bills whose line amounts do not add up to the printed total."""
    flags: list[Flag] = []
    for page in readings:
        if page.kind is not DocKind.BILL or not page.bill_lines:
            continue
        total_val = page.fields.get("total")
        if total_val is None or total_val.status is Status.ABSTAIN or total_val.text is None:
            continue
        total = _paise(total_val.text)
        if total is None:
            continue

        amounts: list[int] = []
        valid = True
        for line in page.bill_lines:
            if line.amount.status is Status.ABSTAIN or line.amount.text is None:
                valid = False
                break
            amount = _paise(line.amount.text)
            if amount is None:
                valid = False
                break
            amounts.append(amount)

        if not valid:
            continue
        line_sum = sum(amounts)
        if line_sum != total:
            flags.append(
                Flag(
                    kind=FlagKind.BILL_TOTAL_MISMATCH,
                    group=Group.MISMATCH,
                    page_id=page.page_id,
                    field="total",
                    evidence=f"lines sum {_rupees(line_sum)}, total {_rupees(total)}",
                    reason=(
                        "The bill items do not add up to the printed total;"
                        " ask billing to check the math."
                    ),
                )
            )
    return flags


def check_room_rent(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag bills where daily room rent exceeds the policy limit."""
    limit = policy.room_rent_limit_per_day
    if limit is None:
        return []

    flags: list[Flag] = []
    cid = _clause_id(policy, "room_rent")
    for page in readings:
        if page.kind is not DocKind.BILL:
            continue
        rent_val = page.fields.get("room_rent_per_day")
        if rent_val is None or rent_val.status is Status.ABSTAIN or rent_val.text is None:
            continue
        rent = _paise(rent_val.text)
        if rent is None:
            continue
        if rent > limit * 100:
            flags.append(
                Flag(
                    kind=FlagKind.ROOM_RENT_OVER_LIMIT,
                    group=Group.MISMATCH,
                    page_id=page.page_id,
                    field="room_rent_per_day",
                    evidence=rent_val.text,
                    reason=(
                        f"Room rent of {_rupees(rent)} per day exceeds your limit of {limit},"
                        " which can cut other charges too."
                    ),
                    clause_id=cid,
                )
            )
    return flags


def check_investigation_only(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag bills containing only diagnostic or stay charges with no treatment."""
    flags: list[Flag] = []
    cid = _clause_id(policy, "investigation_only")
    for page in readings:
        if page.kind is not DocKind.BILL or not page.bill_lines:
            continue
        descriptions = [line.description for line in page.bill_lines]
        all_diag_or_stay = all(_DIAGNOSTIC_OR_STAY_RE.search(d) for d in descriptions)
        any_treatment = any(_TREATMENT_RE.search(d) for d in descriptions)
        if all_diag_or_stay and not any_treatment:
            flags.append(
                Flag(
                    kind=FlagKind.INVESTIGATION_ONLY,
                    group=Group.MISMATCH,
                    page_id=page.page_id,
                    field="bill_lines",
                    evidence=", ".join(descriptions),
                    reason=(
                        "The bill lists only tests and stay charges with no treatment,"
                        " which insurers often reject."
                    ),
                    clause_id=cid,
                )
            )
    return flags
