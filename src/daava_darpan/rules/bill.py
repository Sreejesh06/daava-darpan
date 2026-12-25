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


# A row that takes money off the charges above it, printed as a positive amount.
_DEDUCTION_RE = re.compile(
    r"\b(?:less|discounts?|concessions?|rebates?|waivers?|waived|advances?|deposits?|"
    r"paid|received|refunds?|deduct(?:ion|ions|ed)?|adjust(?:ment|ments|ed)?)\b",
    re.IGNORECASE,
)


def _bill_groups(readings: list[PageReading]) -> list[list[PageReading]]:
    """Bill pages in photo order, each run ending at a page with a readable total.

    A long bill prints its items over several pages and the grand total on the last one, so a page
    with no total (the reader abstained) joins the next page that shows one. A page that shows a
    total closes its run even when that total cannot be parsed; such a run is not checked. Pages
    after the last total form no run: with nothing to compare against, they are not checked.
    """
    groups: list[list[PageReading]] = []
    pending: list[PageReading] = []
    for page in readings:
        if page.kind is not DocKind.BILL:
            continue
        pending.append(page)
        total = page.fields.get("total")
        if total is not None and total.status is not Status.ABSTAIN:
            groups.append(pending)
            pending = []
    return groups


def check_bill_total(readings: list[PageReading], policy: Policy) -> list[Flag]:
    """Flag bills whose items do not add up to the printed total.

    Only lines whose amount and description both reads agree on are summed. Discount, advance and
    deposit lines are taken off; the total may be the gross charges or the net after them. If
    uncertain lines remain, a mismatch is raised only when no deduction is involved and the agreed
    lines alone already exceed the total; otherwise unreadable.py asks for a check of the uncertain
    lines.
    """
    flags: list[Flag] = []
    for group in _bill_groups(readings):
        last = group[-1]
        items = [line for page in group for line in _items(page)]
        if not items:
            continue
        total = _paise(certain(last.fields.get("total")))
        if total is None:
            continue

        charges: list[int] = []
        deductions: list[int] = []
        complete = True
        for line in items:
            amount = (
                _paise(certain(line.amount)) if line.description_status is Status.ACCEPT else None
            )
            if amount is None:
                complete = False
            elif _DEDUCTION_RE.search(line.description):
                deductions.append(amount)
            else:
                charges.append(amount)
        gross = sum(charges)
        net = gross - sum(deductions)
        if total in (gross, net):
            continue
        if not complete and (deductions or gross < total):
            continue

        pages = f" over {len(group)} bill pages" if len(group) > 1 else ""
        if deductions:
            evidence = f"charges {_rupees(gross)} less {_rupees(sum(deductions))} = {_rupees(net)}"
        else:
            evidence = f"{'lines' if complete else 'agreed lines'} sum {_rupees(gross)}"
        flags.append(
            Flag(
                kind=FlagKind.BILL_TOTAL_MISMATCH,
                group=Group.MISMATCH,
                page_id=last.page_id,
                field="total",
                evidence=f"{evidence}{pages}, total {_rupees(total)}",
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
