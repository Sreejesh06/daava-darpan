"""Generate deterministic synthetic hospital claim pack content and plant issues."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta

from ..schema import FIELDS, DocKind, FlagKind, PlantedIssue

HOSPITAL_NAME = "Sample Multispeciality Hospital"
HOSPITAL_SUBTITLE = "12 Model Road, Sample Nagar, Test City - 400001 | Reg. No. SAMPLE-HOSP-001"
POLICY_UIN = "SAMPLE-HEALTH-001"
POLICY_START = date(2024, 4, 1)
MORATORIUM_POLICY_UIN = "SAMPLE-HEALTH-002"  # continuous cover since 01/04/2017
DECLARED_HTN_POLICY_UIN = "SAMPLE-HEALTH-003"  # cover since 01/04/2021, hypertension declared
POLICY_UINS = (POLICY_UIN, MORATORIUM_POLICY_UIN, DECLARED_HTN_POLICY_UIN)
# Admissions 37 to 57 months into SAMPLE-HEALTH-003 cover: past the 36-month wait, before 60,
# so a declared hypertension line is expected and must raise no flag.
DECLARED_HTN_WINDOW = (date(2024, 5, 1), date(2026, 2, 1))
DECLARED_HTN_LINE = "K/C/O HTN on Tab. Amlodipine 5 mg OD."

PATIENTS = (
    "Aarav Sample",
    "Meera Testcase",
    "Rohan Placeholder",
    "Ananya Demo",
    "Vikram Mock",
    "Priya Specimen",
    "Kabir Example",
    "Divya Fiction",
)

DOCTORS = (
    "Dr. S. Sample, MD",
    "Dr. R. Placeholder, MS",
    "Dr. K. Specimen, DNB",
    "Dr. N. Testcase, MD",
)

CLEAN_DIAGNOSES = (
    "Acute Dengue Fever with Thrombocytopenia",
    "Acute Appendicitis (Laparoscopic Appendectomy)",
    "Community-Acquired Pneumonia",
    "Acute Gastroenteritis with Severe Dehydration",
    "Acute Calculous Cholecystitis",
    "Enteric Fever with High-Grade Fever",
)

CLEAN_ONSETS = ("3 days", "4 days", "5 days", "7 days", "10 days", "2 weeks")

FEMALE_PATIENTS = frozenset({"Meera Testcase", "Ananya Demo", "Priya Specimen", "Divya Fiction"})

# "{sex}" is filled from the patient; none of these lines describes a long-standing condition.
CLEAN_HISTORY_SETS = (
    ["Nil significant past medical history.", "No known drug allergies."],
    ["No prior hospitalisation.", "No known drug allergies."],
    ["Nil significant past medical history.", "Non-smoker, no regular medication."],
    ["No known comorbidities.", "No known drug allergies."],
    ["N/K/C/O DM/HTN.", "No prior surgeries."],
    ["Patient is a 58 years {sex}, non-smoker.", "Not a k/c/o asthma."],
    ["Age 62 yrs, no regular medication.", "No k/c/o thyroid disorder."],
)

# Long-standing conditions other than hypertension, so they stay undeclared under every policy.
# Each is undated or began 6+ years before admission, so it predates SAMPLE-HEALTH-003 cover
# (01/04/2021) for every admission in DECLARED_HTN_WINDOW.
PED_HISTORY_PHRASES = (
    "H/o occasional acidity for years",
    "Known case of type 2 diabetes mellitus for 8 years",
    "H/o bronchial asthma since 6 years",
    "k/c/o hypothyroidism for 7 yrs on regular tablets",
)
HTN_HISTORY_PHRASES = ("k/c/o hypertension for 5 yrs",)

# A written onset of years only makes sense for an illness that can last years.
CHRONIC_DIAGNOSES = (
    "Uncontrolled Type 2 Diabetes Mellitus",
    "Acute Exacerbation of Bronchial Asthma",
    "Hypertensive Urgency",
    "Acute Exacerbation of COPD",
)
# Every one of these began before SAMPLE-HEALTH-001 cover (01/04/2024) for any generated admission.
OLD_ONSETS = ("3 years", "4 years", "since 2019", "5 yrs")

CLEAN_ROOM_RENTS = (2500, 3000, 3500, 4000, 4500)

ACTIVE_TREATMENT_LINES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("Doctor Consultation & Inpatient Visits", (3500, 4500, 6000)),
    ("IV Antibiotics & Therapeutic Medications", (6500, 8200, 10500)),
    ("Nursing & Ward Care Charges", (3000, 4000, 5200)),
    ("Procedure & Consumables Charges", (7500, 12000, 16500)),
    ("Pharmacy & Surgical Supplies", (4200, 5800, 7400)),
)

DIAGNOSTIC_TEST_LINES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("Complete Blood Count & Biochemical Panel", (1800, 2200, 2600)),
    ("Ultrasound Whole Abdomen", (2500, 3000, 3500)),
    ("CT Scan Chest / Abdomen", (6500, 7500, 8500)),
    ("ECG & 2D Echocardiography", (2800, 3200, 3800)),
    ("Liver & Renal Function Diagnostic Profile", (2100, 2400, 2900)),
)

CLEAN_MEDICATIONS = (
    "Tab. Paracetamol 500mg - 1 tab SOS for fever x 5 days",
    "Cap. Pantoprazole 40mg - 1 cap before breakfast x 7 days",
    "Oral Rehydration Solution - 1 sachet in 1L water daily x 5 days",
    "Tab. Cefixime 200mg - 1 tab twice daily after meals x 5 days",
)


@dataclass(frozen=True)
class Wording:
    """Every phrase list the rules read; a held-out set swaps all of them at once."""

    clean_history_sets: tuple[list[str], ...]
    clean_onsets: tuple[str, ...]
    ped_phrases: tuple[str, ...]  # never hypertension, so undeclared under every policy
    htn_phrases: tuple[str, ...]
    declared_htn_line: str
    chronic_diagnoses: tuple[str, ...]
    old_onsets: tuple[str, ...]


STANDARD = Wording(
    clean_history_sets=CLEAN_HISTORY_SETS,
    clean_onsets=CLEAN_ONSETS,
    ped_phrases=PED_HISTORY_PHRASES,
    htn_phrases=HTN_HISTORY_PHRASES,
    declared_htn_line=DECLARED_HTN_LINE,
    chronic_diagnoses=CHRONIC_DIAGNOSES,
    old_onsets=OLD_ONSETS,
)

# The 30-day and same-day checks are tested in tests/test_rules.py; planting them would change
# every pack's dates and so the recorded reads.
PLANTABLE_KINDS: tuple[FlagKind, ...] = tuple(
    kind
    for kind in FlagKind
    if kind
    not in (
        FlagKind.UNREADABLE,
        FlagKind.INITIAL_WAIT,
        FlagKind.SHORT_STAY,
        FlagKind.RETAKE_PHOTO,
    )
)


@dataclass
class PageContent:
    """Content of a single synthetic document page."""

    page_id: str
    kind: DocKind
    fields: dict[str, str]
    history_lines: list[str] = field(default_factory=list)
    bill_lines: list[tuple[str, int]] = field(default_factory=list)
    extras: dict[str, str] = field(default_factory=dict)


@dataclass
class PackContent:
    """Complete content for a claim pack before rendering."""

    pack_id: str
    pages: list[PageContent]
    policy_uin: str = POLICY_UIN
    wording: Wording = STANDARD

    def page_of(self, kind: DocKind) -> PageContent | None:
        """Return the first page matching kind, or None if absent."""
        for page in self.pages:
            if page.kind is kind:
                return page
        return None


def format_date(d: date) -> str:
    """Format a date as DD/MM/YYYY."""
    return d.strftime("%d/%m/%Y")


def parse_date(text: str) -> date:
    """Parse a DD/MM/YYYY date string."""
    day, month, year = (int(part) for part in text.split("/"))
    return date(year, month, day)


def format_inr(amount: int) -> str:
    """Format a non-negative rupee amount with Indian digit grouping and ₹ prefix."""
    if amount < 0:
        raise ValueError(f"amount must be non-negative, got {amount}")
    s = str(amount)
    if len(s) <= 3:
        grouped = s
    else:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.append(head[-2:])
            head = head[:-2]
        if head:
            parts.append(head)
        grouped = ",".join(reversed(parts)) + "," + tail
    return f"₹ {grouped}"


def _room_line_description(room_days: int, room_rent: int) -> str:
    return f"Room Charges (Semi-Private, {room_days} days @ {format_inr(room_rent)}/day)"


def build_clean_pack(
    pack_id: str,
    rng: random.Random,
    include_prescription: bool | None = None,
    policy_uin: str = POLICY_UIN,
    wording: Wording = STANDARD,
) -> PackContent:
    """Build a pack with no actionable issue under the given sample policy.

    Under the 7-year policy a long-standing condition may appear: past 60 months of cover it
    is information only, not an issue.
    """
    patient = rng.choice(PATIENTS)
    doctor = rng.choice(DOCTORS)
    diagnosis = rng.choice(CLEAN_DIAGNOSES)
    onset = rng.choice(wording.clean_onsets)
    sex = "female" if patient in FEMALE_PATIENTS else "male"
    history = [line.format(sex=sex) for line in rng.choice(wording.clean_history_sets)]

    # Admission >= 60 days after policy start and <= Dec 2026 so clean onset is post-start
    # and a 3-year planted onset always precedes policy start (01/04/2024).
    admit = date(2024, 6, 1) + timedelta(days=rng.randint(0, 900))
    room_days = rng.randint(2, 5)
    discharge = admit + timedelta(days=room_days)
    room_rent = rng.choice(CLEAN_ROOM_RENTS)

    lo, hi = DECLARED_HTN_WINDOW
    if policy_uin == DECLARED_HTN_POLICY_UIN and lo <= admit < hi:
        history = [wording.declared_htn_line, *(line for line in history if "HTN" not in line)]
    if policy_uin == MORATORIUM_POLICY_UIN and rng.random() < 0.5:
        history.append(rng.choice(wording.ped_phrases + wording.htn_phrases))
    admit_s = format_date(admit)
    discharge_s = format_date(discharge)

    summary = PageContent(
        page_id="p1_discharge_summary",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={
            "patient_name": patient,
            "admission_date": admit_s,
            "discharge_date": discharge_s,
            "diagnosis": diagnosis,
            "onset": onset,
            "hospital_stamp": "yes",
            "doctor_signature": "yes",
        },
        history_lines=history,
        extras={"doctor_name": doctor},
    )

    bill_lines: list[tuple[str, int]] = [
        (_room_line_description(room_days, room_rent), room_rent * room_days),
    ]
    chosen_treatments = rng.sample(ACTIVE_TREATMENT_LINES, k=rng.randint(3, 4))
    for desc, prices in chosen_treatments:
        bill_lines.append((desc, rng.choice(prices)))
    # Include one routine diagnostic line alongside active inpatient care.
    test_desc, test_prices = rng.choice(DIAGNOSTIC_TEST_LINES[:2])
    bill_lines.append((test_desc, rng.choice(test_prices)))

    total = sum(amount for _, amount in bill_lines)
    bill = PageContent(
        page_id="p2_bill",
        kind=DocKind.BILL,
        fields={
            "bill_date": discharge_s,
            "admission_date": admit_s,
            "discharge_date": discharge_s,
            "total": str(total),
            "room_rent_per_day": str(room_rent),
            "room_days": str(room_days),
            "hospital_stamp": "yes",
        },
        bill_lines=bill_lines,
        extras={"patient_name": patient},
    )

    pages = [summary, bill]
    add_rx = rng.random() < 0.6 if include_prescription is None else include_prescription
    if add_rx:
        meds = "\n".join(rng.sample(CLEAN_MEDICATIONS, k=3))
        rx = PageContent(
            page_id="p3_prescription",
            kind=DocKind.PRESCRIPTION,
            fields={
                "prescription_date": discharge_s,
                "doctor_signature": "yes",
            },
            extras={"patient_name": patient, "doctor_name": doctor, "medications": meds},
        )
        pages.append(rx)

    for page in pages:
        assert set(page.fields) == set(FIELDS[page.kind])
    return PackContent(pack_id=pack_id, pages=pages, policy_uin=policy_uin, wording=wording)


def plant_ped_phrase(pack: PackContent, rng: random.Random) -> PlantedIssue:
    """Plant a long-standing condition into the history, as an issue the policy cover allows.

    Under SAMPLE-HEALTH-001 it is inside the waiting period. Under SAMPLE-HEALTH-003 it is an
    undeclared condition past the wait; outside that window the pack moves to 001, because past
    60 months of cover the line is information only.
    """
    summary = pack.page_of(DocKind.DISCHARGE_SUMMARY)
    assert summary is not None
    phrases = pack.wording.ped_phrases
    lo, hi = DECLARED_HTN_WINDOW
    admit = parse_date(summary.fields["admission_date"])
    if pack.policy_uin != DECLARED_HTN_POLICY_UIN or not lo <= admit < hi:
        pack.policy_uin = POLICY_UIN
        phrases = phrases + pack.wording.htn_phrases
    summary.history_lines.append(rng.choice(phrases))
    return PlantedIssue(FlagKind.PED_PHRASE, summary.page_id, "history_lines")


def plant_onset_before_policy(pack: PackContent, rng: random.Random) -> PlantedIssue:
    """Show an illness began before cover: an older prescription, or a chronic illness's onset.

    Planted under SAMPLE-HEALTH-001, whose cover starts on POLICY_START.
    """
    rx = pack.page_of(DocKind.PRESCRIPTION)
    if rx is not None and rng.random() < 0.45:
        earlier = POLICY_START - timedelta(days=rng.randint(30, 400))
        rx.fields["prescription_date"] = format_date(earlier)
        return PlantedIssue(FlagKind.ONSET_BEFORE_POLICY, rx.page_id, "prescription_date")

    summary = pack.page_of(DocKind.DISCHARGE_SUMMARY)
    assert summary is not None
    summary.fields["diagnosis"] = rng.choice(pack.wording.chronic_diagnoses)
    summary.fields["onset"] = rng.choice(pack.wording.old_onsets)
    return PlantedIssue(FlagKind.ONSET_BEFORE_POLICY, summary.page_id, "onset")


def plant_date_mismatch(pack: PackContent, rng: random.Random) -> PlantedIssue:
    """Shift the bill's admission date by a day against the discharge summary."""
    bill = pack.page_of(DocKind.BILL)
    assert bill is not None
    orig = parse_date(bill.fields["admission_date"])
    delta = rng.choice((-1, 1))
    bill.fields["admission_date"] = format_date(orig + timedelta(days=delta))
    return PlantedIssue(FlagKind.DATE_MISMATCH, bill.page_id, "admission_date")


def plant_missing_stamp(pack: PackContent, rng: random.Random) -> PlantedIssue:
    """Remove the hospital stamp from either the discharge summary or the bill."""
    candidates = [p for p in pack.pages if "hospital_stamp" in p.fields]
    target = rng.choice(candidates)
    target.fields["hospital_stamp"] = "no"
    return PlantedIssue(FlagKind.MISSING_STAMP, target.page_id, "hospital_stamp")


def plant_missing_signature(pack: PackContent, rng: random.Random) -> PlantedIssue:
    """Remove the doctor signature from the discharge summary or prescription."""
    candidates = [p for p in pack.pages if "doctor_signature" in p.fields]
    target = rng.choice(candidates)
    target.fields["doctor_signature"] = "no"
    return PlantedIssue(FlagKind.MISSING_SIGNATURE, target.page_id, "doctor_signature")


def plant_bill_total_mismatch(pack: PackContent, rng: random.Random) -> PlantedIssue:
    """Offset the printed bill total by one bill line amount."""
    bill = pack.page_of(DocKind.BILL)
    assert bill is not None
    actual_sum = sum(amount for _, amount in bill.bill_lines)
    non_room = [amount for _, amount in bill.bill_lines[1:]]
    delta = rng.choice(non_room) if non_room else bill.bill_lines[0][1]
    if actual_sum > delta and rng.random() < 0.5:
        wrong_total = actual_sum - delta
    else:
        wrong_total = actual_sum + delta
    bill.fields["total"] = str(wrong_total)
    return PlantedIssue(FlagKind.BILL_TOTAL_MISMATCH, bill.page_id, "total")


def plant_room_rent_over_limit(pack: PackContent, rng: random.Random) -> PlantedIssue:
    """Raise room rent to 7500/day and update the room charge line and total by the delta."""
    del rng
    bill = pack.page_of(DocKind.BILL)
    assert bill is not None
    new_rent = 7500
    room_days = int(bill.fields["room_days"])
    old_room_amount = bill.bill_lines[0][1]
    new_room_amount = new_rent * room_days
    bill.fields["room_rent_per_day"] = str(new_rent)
    bill.bill_lines[0] = (_room_line_description(room_days, new_rent), new_room_amount)
    # Preserve any existing total offset if BILL_TOTAL_MISMATCH was planted earlier.
    bill.fields["total"] = str(int(bill.fields["total"]) + (new_room_amount - old_room_amount))
    return PlantedIssue(FlagKind.ROOM_RENT_OVER_LIMIT, bill.page_id, "room_rent_per_day")


def plant_investigation_only(pack: PackContent, rng: random.Random) -> PlantedIssue:
    """Replace bill items with only room charges and diagnostic test lines."""
    bill = pack.page_of(DocKind.BILL)
    assert bill is not None
    old_sum = sum(amount for _, amount in bill.bill_lines)
    total_offset = int(bill.fields["total"]) - old_sum

    room_rent = int(bill.fields["room_rent_per_day"])
    room_days = int(bill.fields["room_days"])
    new_lines: list[tuple[str, int]] = [
        (_room_line_description(room_days, room_rent), room_rent * room_days),
    ]
    for desc, prices in rng.sample(DIAGNOSTIC_TEST_LINES, k=rng.randint(3, 4)):
        new_lines.append((desc, rng.choice(prices)))

    new_sum = sum(amount for _, amount in new_lines)
    new_total = new_sum + total_offset
    if new_total <= 0:
        new_total = new_sum + new_lines[-1][1]
    bill.bill_lines = new_lines
    bill.fields["total"] = str(new_total)
    return PlantedIssue(FlagKind.INVESTIGATION_ONLY, bill.page_id, "bill_lines")


ISSUE_PLANTERS: dict[FlagKind, Callable[[PackContent, random.Random], PlantedIssue]] = {
    FlagKind.PED_PHRASE: plant_ped_phrase,
    FlagKind.ONSET_BEFORE_POLICY: plant_onset_before_policy,
    FlagKind.DATE_MISMATCH: plant_date_mismatch,
    FlagKind.MISSING_STAMP: plant_missing_stamp,
    FlagKind.MISSING_SIGNATURE: plant_missing_signature,
    FlagKind.BILL_TOTAL_MISMATCH: plant_bill_total_mismatch,
    FlagKind.ROOM_RENT_OVER_LIMIT: plant_room_rent_over_limit,
    FlagKind.INVESTIGATION_ONLY: plant_investigation_only,
}
