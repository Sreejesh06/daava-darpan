"""Bill math, room rent limit, and investigation-only admission checks."""

from __future__ import annotations

import re

from ..schema import BillLine, DocKind, Flag, FlagKind, Group, PageReading, Policy, Status
from .values import certain

_AMOUNT_RE = re.compile(r"^(\d+)(?:\.(\d{2}))?$")
# A row that restates a total ("Grand Total", "Net Payable (Rs.)"), not a charged item.
_TOTAL_ROW_RE = re.compile(
    r"^\s*(?:(?:(?:grand|sub|net|gross|bill)[\s\-]*)?total"
    r"(?:\s+(?:amount|bill|payable|due|in|rs\.?|inr)){0,3}"
    r"|net\s+(?:amount|payable)|(?:amount|balance)\s+(?:payable|due))"
    r"(?:\s*\(?\s*(?:in\s+)?(?:rs\.?|inr|₹)\s*\)?)?\s*[:.\-]?\s*$",
    re.IGNORECASE,
)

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


def _items(page: PageReading) -> list[BillLine]:
    return [line for line in page.bill_lines if not _TOTAL_ROW_RE.match(line.description)]


def _rupees(paise: int) -> str:
    return f"{paise // 100}" if paise % 100 == 0 else f"{paise // 100}.{paise % 100:02d}"


def check_bill_total(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag bills whose items do not add up to the printed total.

    Only lines whose amount and description both reads agree on are summed. If uncertain lines
    remain, a mismatch is raised only when the agreed lines alone already exceed the total;
    otherwise unreadable.py asks for a check of the uncertain lines.
    """
    flags: list[Flag] = []
    for page in readings:
        items = _items(page)
        if page.kind is not DocKind.BILL or not items:
            continue
        total = _paise(certain(page.fields.get("total")))
        if total is None:
            continue

        amounts = [
            _paise(certain(line.amount)) if line.description_status is Status.ACCEPT else None
            for line in items
        ]
        agreed = [a for a in amounts if a is not None]
        line_sum = sum(agreed)
        complete = len(agreed) == len(amounts)
        if line_sum == total or (not complete and line_sum < total):
            continue
        label = "lines sum" if complete else "agreed lines sum"
        flags.append(
            Flag(
                kind=FlagKind.BILL_TOTAL_MISMATCH,
                group=Group.MISMATCH,
                page_id=page.page_id,
                field="total",
                evidence=f"{label} {_rupees(line_sum)}, total {_rupees(total)}",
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
        rent_text = certain(page.fields.get("room_rent_per_day"))
        rent = _paise(rent_text)
        if rent is None:
            continue
        if rent > limit * 100:
            cut = round(100 - limit * 10000 / rent)
            share = f"about {cut}%" if cut >= 1 else "under 1%"
            flags.append(
                Flag(
                    kind=FlagKind.ROOM_RENT_OVER_LIMIT,
                    group=Group.ASK_HOSPITAL,
                    page_id=page.page_id,
                    field="room_rent_per_day",
                    evidence=rent_text,
                    reason=(
                        f"Your room cost Rs {_rupees(rent)} a day; your policy pays up to"
                        f" Rs {limit}. Doctor and nursing fees may be cut by {share}."
                        " Medicines, implants, tests and ICU charges should not be cut; ask"
                        " billing to list them separately."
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
        items = _items(page)
        if page.kind is not DocKind.BILL or not items:
            continue
        if any(line.description_status is not Status.ACCEPT for line in items):
            continue  # a misread item name could hide treatment; unreadable.py asks for a check
        descriptions = [line.description for line in items]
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
                        "This bill shows only tests and room charges. Insurers can refuse"
                        " claims for admissions mainly for tests (standard exclusion Excl04)."
                        " If treatment was given, ask the doctor to write in the summary what it"
                        " was and why admission was needed."
                    ),
                    clause_id=cid,
                )
            )
    return flags
