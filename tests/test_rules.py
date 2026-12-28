"""Unit tests for deterministic claim rules."""

from __future__ import annotations

import re

import pytest

from daava_darpan.pipeline import check_pack
from daava_darpan.policy import POLICY_DIR, load_policy
from daava_darpan.quality import check_retake
from daava_darpan.rules import ALL_RULES
from daava_darpan.rules.bill import (
    check_bill_total,
    check_investigation_only,
    check_room_rent,
)
from daava_darpan.rules.dates import check_date_mismatch, check_initial_wait, check_short_stay
from daava_darpan.rules.history import (
    check_onset_before_policy,
    check_ped_phrase,
    check_prescription_before_cover,
)
from daava_darpan.rules.marks import check_missing_signature, check_missing_stamp
from daava_darpan.rules.unreadable import RULE_DEPENDENT_FIELDS, check_unreadable
from daava_darpan.schema import (
    FIELDS,
    BillLine,
    DocKind,
    Flag,
    FlagKind,
    Group,
    PageReading,
    Policy,
    Status,
    Value,
)

SAMPLE_POLICY_PATH = POLICY_DIR / "SAMPLE-HEALTH-001.yaml"


def _policy(
    *,
    start_date: str = "01/04/2024",
    room_limit: int | None = 5000,
    include_clauses: bool = True,
) -> Policy:
    base = load_policy(SAMPLE_POLICY_PATH)
    return Policy(
        uin=base.uin,
        insurer=base.insurer,
        product=base.product,
        start_date=start_date,
        room_rent_limit_per_day=room_limit,
        ped_waiting_months=base.ped_waiting_months,
        clauses=base.clauses if include_clauses else {},
    )


def _val(text: str | None, page_id: str = "p1", status: Status = Status.ACCEPT) -> Value:
    return Value(text=text, status=status, page_id=page_id)


def _abstain(page_id: str = "p1") -> Value:
    return Value(text=None, status=Status.ABSTAIN, page_id=page_id)


def _assert_reason_concise(flags: list[Flag]) -> None:
    """Every reason: at most 40 words and 3 sentences, and no bare "PED"."""
    for flag in flags:
        assert flag.evidence
        assert len(flag.reason.split()) <= 40, flag.reason
        assert len(re.findall(r"[.!?](?:\s|$)", flag.reason)) <= 3, flag.reason
        assert not re.search(r"\bPED\b", flag.reason), flag.reason


# --- ALL_RULES & pipeline integration ---


def test_all_rules_contains_every_rule() -> None:
    expected = [
        check_ped_phrase,
        check_onset_before_policy,
        check_prescription_before_cover,
        check_date_mismatch,
        check_initial_wait,
        check_short_stay,
        check_bill_total,
        check_room_rent,
        check_investigation_only,
        check_missing_stamp,
        check_missing_signature,
        check_unreadable,
        check_retake,
    ]
    assert ALL_RULES == expected


def test_check_pack_runs_every_rule_and_produces_all_flag_kinds() -> None:
    summary = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={
            "patient_name": _abstain("s1"),
            "admission_date": _val("15/06/2024", "s1"),
            "discharge_date": _val("18/06/2024", "s1"),
            "onset": _val("3 years", "s1"),
            "hospital_stamp": _val("no", "s1"),
            "doctor_signature": _val("no", "s1"),
        },
        history_lines=[_val("K/C/O hypertension", "s1")],
    )
    bill = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={
            "admission_date": _val("16/06/2024", "b1"),
            "discharge_date": _val("18/06/2024", "b1"),
            "total": _val("9000", "b1"),
            "room_rent_per_day": _val("7000", "b1"),
            "hospital_stamp": _val("yes", "b1"),
        },
        bill_lines=[
            BillLine("Room Charges", _val("7000", "b1")),
            BillLine("Blood Lab Test", _val("1000", "b1")),
        ],
    )

    flags = check_pack([summary, bill], _policy())
    _assert_reason_concise(flags)
    # A same-day stay in the first 30 days of cover is tested on its own below.
    assert {f.kind for f in flags} == set(FlagKind) - {
        FlagKind.INITIAL_WAIT,
        FlagKind.SHORT_STAY,
        FlagKind.RETAKE_PHOTO,
    }


# --- history.py: PED_PHRASE ---


@pytest.mark.parametrize(
    "line_text",
    [
        "K/C/O Hypertension",
        "k.c.o. T2DM on medication",
        "k c o asthma",
        "Known case of type 2 diabetes",
        "H/O asthma for 5 years",
        "h/o joint pain since 8 months",
        "History of migraine for 2 yrs",
        "Diabetes - 4 years",
        "Chronic kidney disease",
        "Long-standing hypertension",
        "Long standing back pain",
        "Asthma since childhood",
        "Migraine for years",
        "H/o occasional acidity for years",
        "k/c/o hypertension for 5 yrs",
        "Known case of T2DM",
        "intermittent pain for 3 yrs",
        "K/C/O HTN on Tab Amlodipine",
    ],
)
def test_ped_phrase_positive(line_text: str) -> None:
    page = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={},
        history_lines=[_val(line_text, "s1")],
    )
    flags = check_ped_phrase([page], _policy())
    assert len(flags) == 1
    flag = flags[0]
    assert flag.kind is FlagKind.PED_PHRASE
    assert flag.group is Group.ASK_HOSPITAL
    assert flag.page_id == "s1"
    assert flag.field == "history_lines"
    assert flag.evidence == line_text
    assert flag.clause_id == "Excl01"
    _assert_reason_concise(flags)


@pytest.mark.parametrize(
    "line_text",
    [
        "Fever since 3 days",
        "Cough for 10 days",
        "Acute onset chest pain",
        "H/O loose stools since 3 days",
        "No k/c/o diabetes or hypertension",
        "Not a known case of asthma",
        "No chronic illness",
        "45 years old male with fever since 2 days",
        "No h/o DM for 5 yrs",
        "Denies any chronic illness",
        "No k/c/o DM, HTN",
        "Past history: NIL",
        "Patient is 45 years old",
    ],
)
def test_ped_phrase_negative_recent_or_negated(line_text: str) -> None:
    page = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={},
        history_lines=[_val(line_text, "s1")],
    )
    assert check_ped_phrase([page], _policy()) == []


def test_ped_phrase_skips_abstain_and_handles_missing_clause() -> None:
    page = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={},
        history_lines=[
            _abstain("s1"),
            _val("Chronic asthma", "s1", Status.REVIEW),  # reads disagree: unreadable.py says so
            _val("Chronic bronchial asthma", "s1"),
        ],
    )
    flags = check_ped_phrase([page], _policy(include_clauses=False))
    assert [f.evidence for f in flags] == ["Chronic bronchial asthma"]
    assert flags[0].clause_id is None


# --- history.py: ONSET_BEFORE_POLICY ---


@pytest.mark.parametrize("onset_text", ["3 years", "8 months", "1 year 2 months"])
def test_onset_before_policy_positive(onset_text: str) -> None:
    page = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={
            "admission_date": _val("15/06/2024", "s1"),
            "onset": _val(onset_text, "s1"),
        },
    )
    flags = check_onset_before_policy([page], _policy(start_date="01/04/2024"))
    assert len(flags) == 1
    flag = flags[0]
    assert flag.kind is FlagKind.ONSET_BEFORE_POLICY
    assert flag.group is Group.ASK_HOSPITAL
    assert flag.page_id == "s1"
    assert flag.field == "onset"
    assert flag.evidence == onset_text
    assert flag.clause_id == "Excl01"
    _assert_reason_concise(flags)


@pytest.mark.parametrize(
    ("admission_date", "onset_text"),
    [
        ("15/06/2024", "10 days"),
        ("01/05/2024", "30 days"),  # exact policy start date (01/04/2024) is not before
        ("not-a-date", "3 years"),
        ("15/06/2024", "unknown"),
        ("15/06/2024", "-3 years"),
    ],
)
def test_onset_before_policy_negative_and_unparseable(admission_date: str, onset_text: str) -> None:
    page = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={
            "admission_date": _val(admission_date, "s1"),
            "onset": _val(onset_text, "s1"),
        },
    )
    assert check_onset_before_policy([page], _policy(start_date="01/04/2024")) == []


def test_onset_before_policy_missing_clause_and_abstain() -> None:
    abstain_page = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={"admission_date": _val("15/06/2024", "s1"), "onset": _abstain("s1")},
    )
    assert check_onset_before_policy([abstain_page], _policy()) == []

    flagged_page = PageReading(
        page_id="s2",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={
            "admission_date": _val("15/06/2024", "s2"),
            "onset": _val("2 years", "s2"),
        },
    )
    flags = check_onset_before_policy([flagged_page], _policy(include_clauses=False))
    assert len(flags) == 1
    assert flags[0].clause_id is None


# --- dates.py: DATE_MISMATCH ---


def test_date_mismatch_between_summary_and_bill() -> None:
    summary = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={
            "admission_date": _val("10/06/2024", "s1"),
            "discharge_date": _val("15/06/2024", "s1"),
        },
    )
    bill = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={
            "admission_date": _val("11/06/2024", "b1"),
            "discharge_date": _val("16/06/2024", "b1"),
        },
    )
    flags = check_date_mismatch([summary, bill], _policy())
    assert len(flags) == 2
    assert {f.field for f in flags} == {"admission_date", "discharge_date"}
    assert all(f.kind is FlagKind.DATE_MISMATCH for f in flags)
    assert all(f.group is Group.MISMATCH for f in flags)
    assert all(f.page_id == "b1" for f in flags)
    assert all(f.clause_id is None for f in flags)
    _assert_reason_concise(flags)


def test_date_mismatch_discharge_before_admission() -> None:
    summary = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={
            "admission_date": _val("15/06/2024", "s1"),
            "discharge_date": _val("12/06/2024", "s1"),
        },
    )
    flags = check_date_mismatch([summary], _policy())
    assert len(flags) == 1
    assert flags[0].kind is FlagKind.DATE_MISMATCH
    assert flags[0].page_id == "s1"
    assert flags[0].field == "discharge_date"
    _assert_reason_concise(flags)


def test_prescription_before_cover() -> None:
    rx = PageReading(
        page_id="rx1",
        kind=DocKind.PRESCRIPTION,
        fields={"prescription_date": _val("10/06/2023", "rx1")},
    )
    assert check_date_mismatch([rx], _policy(start_date="01/04/2024")) == []
    flags = check_prescription_before_cover([rx], _policy(start_date="01/04/2024"))
    assert len(flags) == 1
    flag = flags[0]
    assert flag.kind is FlagKind.ONSET_BEFORE_POLICY
    assert flag.group is Group.ASK_HOSPITAL
    assert flag.clause_id == "Excl01"
    assert flag.page_id == "rx1"
    assert flag.field == "prescription_date"
    assert flag.evidence == "10/06/2023"
    assert "10/06/2023" in flag.reason and "typo" not in flag.reason.lower()
    _assert_reason_concise(flags)


def test_date_mismatch_negative_and_unparseable() -> None:
    summary = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={
            "admission_date": _val("01/06/2024", "s1"),
            "discharge_date": _val("01/06/2024", "s1"),
        },
    )
    bill = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={
            "admission_date": _val("1/6/2024", "b1"),
            "discharge_date": _val("01/06/2024", "b1"),
        },
    )
    rx = PageReading(
        page_id="rx1",
        kind=DocKind.PRESCRIPTION,
        fields={"prescription_date": _val("01/04/2024", "rx1")},
    )
    assert check_date_mismatch([summary, bill, rx], _policy(start_date="01/04/2024")) == []

    bad_dates = [
        PageReading(
            page_id="s2",
            kind=DocKind.DISCHARGE_SUMMARY,
            fields={
                "admission_date": _val("2024-06-01", "s2"),
                "discharge_date": _val("32/01/2024", "s2"),
            },
        ),
        PageReading(
            page_id="b2",
            kind=DocKind.BILL,
            fields={
                "admission_date": _val("01/06/24", "b2"),
                "discharge_date": _abstain("b2"),
            },
        ),
        PageReading(
            page_id="rx2",
            kind=DocKind.PRESCRIPTION,
            fields={"prescription_date": _val("June 2023", "rx2")},
        ),
    ]
    assert check_date_mismatch(bad_dates, _policy()) == []


# --- bill.py: BILL_TOTAL_MISMATCH, ROOM_RENT_OVER_LIMIT, INVESTIGATION_ONLY ---


def test_bill_total_mismatch_positive_and_negative() -> None:
    bad_bill = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={"total": _val("5000", "b1")},
        bill_lines=[
            BillLine("Room Rent", _val("3000", "b1")),
            BillLine("Pharmacy", _val("1500", "b1")),
        ],
    )
    flags = check_bill_total([bad_bill], _policy())
    assert len(flags) == 1
    assert flags[0].kind is FlagKind.BILL_TOTAL_MISMATCH
    assert flags[0].group is Group.MISMATCH
    assert flags[0].page_id == "b1"
    assert flags[0].field == "total"
    assert flags[0].clause_id is None
    _assert_reason_concise(flags)

    good_bill = PageReading(
        page_id="b2",
        kind=DocKind.BILL,
        fields={"total": _val("4,500", "b2")},
        bill_lines=[
            BillLine("Room Rent", _val("3,000", "b2")),
            BillLine("Pharmacy", _val("1500", "b2")),
        ],
    )
    assert check_bill_total([good_bill], _policy()) == []


def test_bill_total_skips_empty_unparseable_and_abstain() -> None:
    pages = [
        PageReading(
            page_id="b_empty",
            kind=DocKind.BILL,
            fields={"total": _val("5000", "b_empty")},
            bill_lines=[],
        ),
        PageReading(
            page_id="b_bad_line",
            kind=DocKind.BILL,
            fields={"total": _val("5000", "b_bad_line")},
            bill_lines=[
                BillLine("Room", _val("3000", "b_bad_line")),
                BillLine("Lab", _val("Rs 1000", "b_bad_line")),
            ],
        ),
        PageReading(
            page_id="b_bad_total",
            kind=DocKind.BILL,
            fields={"total": _val("5000.5.0", "b_bad_total")},
            bill_lines=[BillLine("Room", _val("3000", "b_bad_total"))],
        ),
        PageReading(
            page_id="b_abstain",
            kind=DocKind.BILL,
            fields={"total": _val("5000", "b_abstain")},
            bill_lines=[
                BillLine("Room", _val("3000", "b_abstain")),
                BillLine("Lab", _abstain("b_abstain")),
            ],
        ),
    ]
    assert check_bill_total(pages, _policy()) == []


def test_room_rent_over_limit_positive_negative_and_none_limit() -> None:
    over = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={"room_rent_per_day": _val("7000", "b1")},
    )
    flags = check_room_rent([over], _policy(room_limit=5000))
    assert len(flags) == 1
    assert flags[0].kind is FlagKind.ROOM_RENT_OVER_LIMIT
    assert flags[0].group is Group.ASK_HOSPITAL  # the billing desk can itemise the charges
    assert flags[0].page_id == "b1"
    assert flags[0].field == "room_rent_per_day"
    assert flags[0].evidence == "7000"
    assert flags[0].reason == (
        "Your room cost Rs 7000 a day; your policy pays up to Rs 5000."
        " Doctor and nursing fees may be cut by about 29%."
        " Medicines, implants, tests and ICU charges should not be cut; ask billing to list"
        " them separately."
    )
    assert flags[0].clause_id == "C3.1"
    _assert_reason_concise(flags)

    # Missing clause topic -> clause_id None.
    no_clause_flags = check_room_rent([over], _policy(room_limit=5000, include_clauses=False))
    assert len(no_clause_flags) == 1
    assert no_clause_flags[0].clause_id is None

    # None room rent limit -> skipped.
    assert check_room_rent([over], _policy(room_limit=None)) == []

    # At limit, unparseable, and ABSTAIN -> no flags.
    at_limit = PageReading(
        page_id="b2",
        kind=DocKind.BILL,
        fields={"room_rent_per_day": _val("5000", "b2")},
    )
    unparseable = PageReading(
        page_id="b3",
        kind=DocKind.BILL,
        fields={"room_rent_per_day": _val("approx 7000", "b3")},
    )
    abstain = PageReading(
        page_id="b4",
        kind=DocKind.BILL,
        fields={"room_rent_per_day": _abstain("b4")},
    )
    assert check_room_rent([at_limit, unparseable, abstain], _policy(room_limit=5000)) == []


def test_room_rent_just_over_limit_says_under_one_percent() -> None:
    page = PageReading(page_id="b1", kind=DocKind.BILL, fields={"room_rent_per_day": _val("5001")})
    [flag] = check_room_rent([page], _policy(room_limit=5000))
    assert "by under 1%" in flag.reason and "about 0%" not in flag.reason
    _assert_reason_concise([flag])


def test_investigation_only_positive_and_negative() -> None:
    diag_bill = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={},
        bill_lines=[
            BillLine("Room Rent", _val("3000", "b1")),
            BillLine("Pathology Lab Test", _val("1200", "b1")),
            BillLine("Chest X-Ray", _val("600", "b1")),
            BillLine("Doctor Consultation", _val("800", "b1")),
            BillLine("ECG", _val("400", "b1")),
        ],
    )
    flags = check_investigation_only([diag_bill], _policy())
    assert len(flags) == 1
    assert flags[0].kind is FlagKind.INVESTIGATION_ONLY
    assert flags[0].group is Group.MISMATCH
    assert flags[0].page_id == "b1"
    assert flags[0].field == "bill_lines"
    assert flags[0].clause_id == "Excl04"
    assert flags[0].reason == (
        "This bill shows only tests and room charges. Insurers can refuse claims for admissions"
        " mainly for tests (standard exclusion Excl04). If treatment was given, ask the doctor"
        " to write in the summary what it was and why admission was needed."
    )
    _assert_reason_concise(flags)

    no_clause = check_investigation_only([diag_bill], _policy(include_clauses=False))
    assert len(no_clause) == 1
    assert no_clause[0].clause_id is None

    treated_bill = PageReading(
        page_id="b2",
        kind=DocKind.BILL,
        fields={},
        bill_lines=[
            BillLine("Room Rent", _val("3000", "b2")),
            BillLine("Blood Test", _val("1200", "b2")),
            BillLine("Pharmacy Medicines", _val("2500", "b2")),
        ],
    )
    icu_bill = PageReading(
        page_id="b3",
        kind=DocKind.BILL,
        fields={},
        bill_lines=[BillLine("ICU Bed Charges", _val("8000", "b3"))],
    )
    unclassified_bill = PageReading(
        page_id="b4",
        kind=DocKind.BILL,
        fields={},
        bill_lines=[
            BillLine("Room Rent", _val("3000", "b4")),
            BillLine("Miscellaneous Consumables", _val("500", "b4")),
        ],
    )
    empty_bill = PageReading(page_id="b5", kind=DocKind.BILL, fields={}, bill_lines=[])
    assert (
        check_investigation_only([treated_bill, icu_bill, unclassified_bill, empty_bill], _policy())
        == []
    )


@pytest.mark.parametrize(
    "line_desc",
    [
        "Room Charges (Semi-Private, 2 days @ ₹ 2,500/day)",
        "Complete Blood Count & Biochemical Panel",
        "Liver & Renal Function Diagnostic Profile",
        "ECG & 2D Echocardiography",
        "CT Scan Chest / Abdomen",
        "Ultrasound Whole Abdomen",
    ],
)
def test_investigation_only_recognizes_common_diagnostic_lines(line_desc: str) -> None:
    bill = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={},
        bill_lines=[BillLine(line_desc, _val("1500", "b1"))],
    )
    flags = check_investigation_only([bill], _policy())
    assert len(flags) == 1
    assert flags[0].kind is FlagKind.INVESTIGATION_ONLY
    _assert_reason_concise(flags)


@pytest.mark.parametrize(
    "descriptions",
    [
        [
            "Room Charges (Semi-Private, 2 days @ ₹ 2,500/day)",
            "Complete Blood Count & Biochemical Panel",
            "Liver & Renal Function Diagnostic Profile",
        ],
        [
            "Room Charges (Semi-Private, 2 days @ ₹ 2,500/day)",
            "ECG & 2D Echocardiography",
            "CT Scan Chest / Abdomen",
            "Ultrasound Whole Abdomen",
        ],
    ],
)
def test_investigation_only_flags_diagnostic_profile_bills(descriptions: list[str]) -> None:
    bill = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={},
        bill_lines=[BillLine(desc, _val("2500", "b1")) for desc in descriptions],
    )
    flags = check_investigation_only([bill], _policy())
    assert len(flags) == 1
    assert flags[0].kind is FlagKind.INVESTIGATION_ONLY
    assert flags[0].clause_id == "Excl04"
    _assert_reason_concise(flags)


def test_investigation_only_does_not_flag_bill_with_pharmacy_and_consumables() -> None:
    bill = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={},
        bill_lines=[
            BillLine("Room Charges (Semi-Private, 2 days @ ₹ 2,500/day)", _val("5000", "b1")),
            BillLine("Complete Blood Count & Biochemical Panel", _val("1800", "b1")),
            BillLine("Pharmacy & Consumables", _val("3200", "b1")),
        ],
    )
    assert check_investigation_only([bill], _policy()) == []


# --- marks.py: MISSING_STAMP & MISSING_SIGNATURE ---


def test_missing_stamp_positive_and_negative() -> None:
    pages = [
        PageReading(
            page_id="s1",
            kind=DocKind.DISCHARGE_SUMMARY,
            fields={"hospital_stamp": _val("no", "s1")},
        ),
        PageReading(
            page_id="b1",
            kind=DocKind.BILL,
            fields={"hospital_stamp": _val("NO", "b1")},
        ),
        PageReading(
            page_id="b2",
            kind=DocKind.BILL,
            fields={"hospital_stamp": _val("yes", "b2")},
        ),
        PageReading(
            page_id="b3",
            kind=DocKind.BILL,
            fields={"hospital_stamp": _abstain("b3")},
        ),
        PageReading(
            page_id="rx1",
            kind=DocKind.PRESCRIPTION,
            fields={"hospital_stamp": _val("no", "rx1")},
        ),
    ]
    flags = check_missing_stamp(pages, _policy())
    assert [(f.page_id, f.field, f.kind, f.group) for f in flags] == [
        ("s1", "hospital_stamp", FlagKind.MISSING_STAMP, Group.ASK_HOSPITAL),
        ("b1", "hospital_stamp", FlagKind.MISSING_STAMP, Group.ASK_HOSPITAL),
    ]
    _assert_reason_concise(flags)


def test_missing_signature_positive_and_negative() -> None:
    pages = [
        PageReading(
            page_id="s1",
            kind=DocKind.DISCHARGE_SUMMARY,
            fields={"doctor_signature": _val("no", "s1")},
        ),
        PageReading(
            page_id="rx1",
            kind=DocKind.PRESCRIPTION,
            fields={"doctor_signature": _val("No", "rx1")},
        ),
        PageReading(
            page_id="rx2",
            kind=DocKind.PRESCRIPTION,
            fields={"doctor_signature": _val("yes", "rx2")},
        ),
        PageReading(
            page_id="s2",
            kind=DocKind.DISCHARGE_SUMMARY,
            fields={"doctor_signature": _abstain("s2")},
        ),
        PageReading(
            page_id="b1",
            kind=DocKind.BILL,
            fields={"doctor_signature": _val("no", "b1")},
        ),
    ]
    flags = check_missing_signature(pages, _policy())
    # The summary's last page (s2) could not be read, so its signature is not judged.
    assert [(f.page_id, f.field, f.kind, f.group) for f in flags] == [
        ("rx1", "doctor_signature", FlagKind.MISSING_SIGNATURE, Group.ASK_HOSPITAL),
    ]
    _assert_reason_concise(flags)


def _summary(page_id: str, signature: Value | None) -> PageReading:
    fields = {"doctor_signature": signature} if signature is not None else {}
    return PageReading(page_id=page_id, kind=DocKind.DISCHARGE_SUMMARY, fields=fields)


def test_single_page_summary_without_signature_is_flagged() -> None:
    flags = check_missing_signature([_summary("s1", _val("no", "s1"))], _policy())
    assert [(f.page_id, f.kind) for f in flags] == [("s1", FlagKind.MISSING_SIGNATURE)]
    _assert_reason_concise(flags)


def test_multi_page_summary_unsigned_is_flagged_once_on_its_last_page() -> None:
    pages = [_summary(p, _val("no", p)) for p in ("s1", "s2", "s3")]
    flags = check_missing_signature(pages, _policy())
    assert [(f.page_id, f.kind) for f in flags] == [("s3", FlagKind.MISSING_SIGNATURE)]
    _assert_reason_concise(flags)


def test_multi_page_summary_signed_on_its_last_page_is_not_flagged() -> None:
    pages = [_summary("s1", _val("no", "s1")), _summary("s2", _val("yes", "s2"))]
    assert check_missing_signature(pages, _policy()) == []


def test_multi_page_summary_signed_on_any_page_is_not_flagged() -> None:
    pages = [_summary("s1", _val("yes", "s1")), _summary("s2", _val("no", "s2"))]
    assert check_missing_signature(pages, _policy()) == []


def test_summary_pages_between_other_pages_still_form_one_document() -> None:
    bill = PageReading(page_id="b1", kind=DocKind.BILL, fields={})
    pages = [_summary("s1", _val("no", "s1")), bill, _summary("s2", _val("no", "s2"))]
    flags = check_missing_signature(pages, _policy())
    assert [f.page_id for f in flags] == ["s2"]


# --- unreadable.py: UNREADABLE ---


def test_unreadable_flags_abstain_everywhere_and_review_on_dependent_fields() -> None:
    summary = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={
            "patient_name": _abstain("s1"),
            "diagnosis": _val("Viral fever", "s1", Status.REVIEW),  # non-dependent REVIEW
            "admission_date": Value(
                "10/06/2024", Status.REVIEW, "s1", ("10/06/2024", "16/06/2024")
            ),
            "discharge_date": _val("15/06/2024", "s1", Status.ACCEPT),
        },
    )
    history = PageReading(
        page_id="s2",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={},
        history_lines=[
            _abstain("s2"),
            Value("K/C/O DM", Status.REVIEW, "s2", ("K/C/O DM", "K/C/O HTN")),
        ],
    )
    bill = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={
            "bill_date": _val("15/06/2024", "b1", Status.REVIEW),  # non-dependent REVIEW
            "total": Value("57100", Status.REVIEW, "b1", ("57100", "51700")),
        },
        bill_lines=[BillLine("Lab Test", _abstain("b1"))],
    )

    flags = check_unreadable([summary, history, bill], _policy())
    _assert_reason_concise(flags)
    assert all(f.kind is FlagKind.UNREADABLE for f in flags)
    assert all(f.group is Group.CANNOT_READ for f in flags)
    assert all(f.clause_id is None for f in flags)

    by_key = {(f.page_id, f.field): f for f in flags}
    assert set(by_key) == {
        ("s1", "patient_name"),
        ("s1", "admission_date"),
        ("s2", "history_lines"),
        ("b1", "total"),
        ("b1", "bill_lines"),
    }

    history_flags = {f.reason.split(".")[0]: f for f in flags if f.field == "history_lines"}
    assert set(history_flags) == {
        "A past-history line could not be read",
        "A past-history line could not be read for certain",
    }
    assert all("affect whether this claim is paid" in f.reason for f in history_flags.values())
    review_line = history_flags["A past-history line could not be read for certain"]
    assert review_line.evidence == "K/C/O DM or K/C/O HTN"

    for abstain_key in (("s1", "patient_name"), ("b1", "bill_lines")):
        reason = by_key[abstain_key].reason.lower()
        assert "could not" in reason and " or " not in by_key[abstain_key].evidence

    total = by_key[("b1", "total")]
    assert total.evidence == "57100 or 51700"
    assert total.reason == (
        "We read the bill total as 57100 or 51700. Look at the paper and confirm the right value."
    )
    assert "two readings" not in total.reason
    assert by_key[("s1", "admission_date")].reason.startswith(
        "We read the admission date as 10/06/2024 or 16/06/2024."
    )


def test_unreadable_review_without_reads_asks_for_a_check() -> None:
    page = PageReading(
        page_id="p1",
        kind=DocKind.BILL,
        fields={
            "room_days": _val("3", "p1", Status.ABSTAIN),
            "total": _val("x", "p1", Status.REVIEW),
        },
    )
    reasons = sorted(f.reason for f in check_unreadable([page], _policy()))
    assert reasons == [
        "We could not read the bill total for certain."
        " Look at the paper and confirm the right value.",
        "We could not read the number of room days on this page. Look at the paper and confirm it.",
    ]


def test_blurry_page_collapses_to_one_card() -> None:
    blurry = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={name: _abstain("b1") for name in FIELDS[DocKind.BILL]},
        bill_lines=[BillLine("Room", _abstain("b1"))],
    )
    summary = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={name: _val("x", "s1", Status.REVIEW) for name in RULE_DEPENDENT_FIELDS},
    )
    [bill_flag] = check_unreadable([summary, blurry], _policy())[1:]
    assert (bill_flag.page_id, bill_flag.field, bill_flag.group) == (
        "b1",
        "page",
        Group.CANNOT_READ,
    )
    assert bill_flag.reason == (
        "Page 2 (bill) is too blurry: 8 items could not be checked, including bill total and"
        " admission date. Retake the photo flat, in daylight, with the whole page in frame,"
        " then check again."
    )
    [summary_flag] = check_unreadable([summary], _policy())
    assert summary_flag.field == "page" and "Page 1 (discharge summary)" in summary_flag.reason
    _assert_reason_concise([bill_flag, summary_flag])
    two = PageReading("b2", DocKind.BILL, {"total": _abstain("b2"), "room_days": _abstain("b2")})
    assert [f.field for f in check_unreadable([two], _policy())] == ["total", "room_days"]


def test_disagreeing_bill_item_name_blocks_investigation_only() -> None:
    bill = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={},
        bill_lines=[
            BillLine("CT Charges", _val("3000", "b1"), Status.REVIEW),  # other read: OT Charges
            BillLine("Room Rent", _val("2000", "b1")),
        ],
    )
    assert check_investigation_only([bill], _policy()) == []
    flags = check_pack([bill], _policy())
    assert [(f.kind, f.field) for f in flags] == [(FlagKind.UNREADABLE, "bill_lines")]
    assert "item name" in flags[0].reason


def test_unreadable_covers_all_eight_dependent_review_fields() -> None:
    expected_fields = {
        "admission_date",
        "discharge_date",
        "onset",
        "total",
        "room_rent_per_day",
        "hospital_stamp",
        "doctor_signature",
        "prescription_date",
    }
    assert RULE_DEPENDENT_FIELDS == expected_fields

    for name in expected_fields:
        page = PageReading(
            page_id="p1",
            kind=DocKind.DISCHARGE_SUMMARY,
            fields={
                name: _val("x", "p1", Status.REVIEW),
                "diagnosis": _val("x", "p1", Status.REVIEW),
            },
        )
        flags = check_unreadable([page], _policy())
        assert [f.field for f in flags] == [name]
        _assert_reason_concise(flags)


def test_unreadable_negative_when_all_accept() -> None:
    page = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={"admission_date": _val("10/06/2024", "s1", Status.ACCEPT)},
        history_lines=[_val("Fever 2 days", "s1", Status.ACCEPT)],
        bill_lines=[BillLine("Room", _val("3000", "s1", Status.ACCEPT))],
    )
    assert check_unreadable([page], _policy()) == []


def test_transfusion_bill_is_treatment_not_investigation_only():
    bill = PageReading(
        page_id="p2",
        kind=DocKind.BILL,
        fields={},
        bill_lines=[
            BillLine("Room Charges (General Ward, 2 days)", _val("2000")),
            BillLine("Blood Transfusion (2 units)", _val("3000")),
            BillLine("Complete Blood Count", _val("400")),
        ],
    )
    assert check_investigation_only([bill], _policy()) == []


def test_bill_total_adds_paise_exactly() -> None:
    def bill(total: str) -> PageReading:
        return PageReading(
            page_id="b1",
            kind=DocKind.BILL,
            fields={"total": _val(total, "b1")},
            bill_lines=[
                BillLine("Room", _val("100.50", "b1")),
                BillLine("Lab", _val("100.50", "b1")),
            ],
        )

    assert check_bill_total([bill("201")], _policy()) == []
    [flag] = check_bill_total([bill("200")], _policy())
    assert flag.evidence == "lines sum 201, total 200"


def test_uncertain_bill_amount_is_shown_to_the_user() -> None:
    page = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={},
        bill_lines=[BillLine("Room", Value("5000", Status.REVIEW, "b1", ("5000", "2000")))],
    )
    [flag] = check_unreadable([page], _policy())
    assert flag.group is Group.CANNOT_READ and flag.field == "bill_lines"


# --- only values both reads agree on drive actionable flags ---


def _review(text: str, page_id: str) -> Value:
    return Value(text, Status.REVIEW, page_id, (text, "x"))


def test_disagreeing_bill_admission_date_only_asks_for_a_check() -> None:
    summary = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={"admission_date": _val("10/06/2024", "s1")},
    )
    bill = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={"admission_date": _review("11/06/2024", "b1")},
    )
    # These one-field pages have nothing accepted, so each also gets a retake card.
    flags = [
        f for f in check_pack([summary, bill], _policy()) if f.kind is not FlagKind.RETAKE_PHOTO
    ]
    assert [f.kind for f in flags] == [FlagKind.UNREADABLE]
    assert (flags[0].page_id, flags[0].field) == ("b1", "admission_date")


def test_review_values_never_drive_actionable_flags() -> None:
    summary = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={
            "admission_date": _review("15/06/2024", "s1"),
            "discharge_date": _review("12/06/2024", "s1"),
            "onset": _review("3 years", "s1"),
            "hospital_stamp": _review("no", "s1"),
            "doctor_signature": _review("no", "s1"),
        },
        history_lines=[_review("K/C/O HTN", "s1")],
    )
    bill = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={"total": _review("9000", "b1"), "room_rent_per_day": _review("9000", "b1")},
        bill_lines=[BillLine("Pharmacy", _val("3000", "b1"))],
    )
    rx = PageReading(
        page_id="rx1",
        kind=DocKind.PRESCRIPTION,
        fields={"prescription_date": _review("01/01/2020", "rx1")},
    )
    # Pages with nothing accepted also get a retake card; this test is about the rest.
    flags = [
        f for f in check_pack([summary, bill, rx], _policy()) if f.kind is not FlagKind.RETAKE_PHOTO
    ]
    assert {f.kind for f in flags} == {FlagKind.UNREADABLE}
    keys = [(f.page_id, f.field) for f in flags]
    assert len(keys) == len(set(keys))  # one please-check flag per field
    # Six uncertain values on the summary collapse into one retake-the-photo card.
    assert (
        ("s1", "page") in keys and ("b1", "total") in keys and ("rx1", "prescription_date") in keys
    )


# --- bill totals: total rows and uncertain lines ---


def _bill(total: str, lines: list[tuple[str, Value]]) -> PageReading:
    return PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={"total": _val(total, "b1")},
        bill_lines=[BillLine(desc, amount) for desc, amount in lines],
    )


@pytest.mark.parametrize(
    "total_row",
    [
        "Total",
        "TOTAL",
        "Grand Total",
        "Sub Total",
        "Subtotal",
        "Net Amount",
        "Amount Payable",
        "Net Payable",
        "Total Amount (Rs.)",
        "Grand Total:",
    ],
)
def test_total_row_inside_the_table_is_not_summed(total_row: str) -> None:
    bill = _bill(
        "12000",
        [
            ("Room Charges", _val("5000", "b1")),
            ("Pharmacy", _val("7000", "b1")),
            (total_row, _val("12000", "b1")),
        ],
    )
    assert check_bill_total([bill], _policy()) == []


def test_item_named_total_is_still_summed() -> None:
    bill = _bill(
        "150000",
        [("Total Knee Replacement", _val("140000", "b1")), ("Room", _val("10000", "b1"))],
    )
    assert check_bill_total([bill], _policy()) == []
    [flag] = check_bill_total(
        [_bill("10000", [("Total Knee Replacement", _val("140000"))])], _policy()
    )
    assert flag.kind is FlagKind.BILL_TOTAL_MISMATCH


def test_uncertain_line_with_mismatch_is_left_to_the_please_check_flag() -> None:
    bill = _bill(
        "12000",
        [("Room Charges", _review("5000", "b1")), ("Pharmacy", _val("6000", "b1"))],
    )
    assert check_bill_total([bill], _policy()) == []
    assert [f.field for f in check_pack([bill], _policy())] == ["bill_lines"]


def test_total_row_does_not_block_investigation_only() -> None:
    bill = _bill(
        "3000",
        [("Room Rent", _val("1800", "b1")), ("CBC", _val("1200", "b1")), ("Total", _val("3000"))],
    )
    assert [f.kind for f in check_investigation_only([bill], _policy())] == [
        FlagKind.INVESTIGATION_ONLY
    ]


@pytest.mark.parametrize(
    "total_row",
    ["Total Amount Payable", "Bill Total", "Gross Total", "Total Amount (in Rs.)", "Balance Due"],
)
def test_more_total_row_wordings_are_not_summed(total_row: str) -> None:
    lines = [("Room", _val("5000", "b1")), ("OT", _val("7000", "b1")), (total_row, _val("12000"))]
    assert check_bill_total([_bill("12000", lines)], _policy()) == []


def test_agreed_lines_already_over_the_total_raise_a_mismatch() -> None:
    lines = [
        ("Room", _val("8000", "b1")),
        ("Pharmacy", _val("9000", "b1")),
        ("Lab", _abstain("b1")),
    ]
    [flag] = check_bill_total([_bill("12000", lines)], _policy())
    assert flag.kind is FlagKind.BILL_TOTAL_MISMATCH
    assert flag.evidence == "agreed lines sum 17000, total 12000"
    flags = check_pack([_bill("12000", lines)], _policy())
    assert sorted(f.kind.value for f in flags) == ["bill_total_mismatch", "unreadable"]


def test_line_with_disagreeing_name_is_not_summed() -> None:
    bill = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={"total": _val("5000", "b1")},
        bill_lines=[
            BillLine("Room", _val("5000", "b1")),
            BillLine("Grand Tota1", _val("5000", "b1"), Status.REVIEW),  # maybe the total row
        ],
    )
    assert check_bill_total([bill], _policy()) == []


# --- bill totals on real bill shapes: several pages, discounts, advances ---


def _bill_page(page_id: str, total: str | None, lines: list[tuple[str, str]]) -> PageReading:
    fields = {"total": _val(total, page_id) if total is not None else _abstain(page_id)}
    return PageReading(
        page_id=page_id,
        kind=DocKind.BILL,
        fields=fields,
        bill_lines=[BillLine(desc, _val(amount, page_id)) for desc, amount in lines],
    )


def test_bill_spread_over_two_pages_is_summed_up_to_its_total() -> None:
    first = _bill_page("b1", None, [("Room charges", "10500"), ("Pharmacy", "8200")])
    last = _bill_page("b2", "24700", [("Lab tests", "6000")])
    assert check_bill_total([first, last], _policy()) == []
    [flag] = check_bill_total(
        [first, _bill_page("b2", "25700", [("Lab tests", "6000")])], _policy()
    )
    assert flag.page_id == "b2"
    assert flag.evidence == "lines sum 24700 over 2 bill pages, total 25700"


def test_separate_bills_each_check_against_their_own_total() -> None:
    main = _bill_page("b1", "18700", [("Room charges", "10500"), ("Pharmacy", "8200")])
    pharmacy = _bill_page("b2", "1200", [("Tab. Cefixime", "700"), ("ORS", "500")])
    assert check_bill_total([main, pharmacy], _policy()) == []


@pytest.mark.parametrize(
    "deduction", ["Less: discount", "Discount", "Concession", "Less advance paid", "Deposit"]
)
def test_deduction_lines_are_taken_off_not_added(deduction: str) -> None:
    lines = [("Room charges", "10500"), ("Pharmacy", "8200"), (deduction, "2000")]
    assert check_bill_total([_bill_page("b1", "16700", lines)], _policy()) == []  # net
    assert check_bill_total([_bill_page("b1", "18700", lines)], _policy()) == []  # gross
    [flag] = check_bill_total([_bill_page("b1", "15000", lines)], _policy())
    assert flag.evidence == "charges 18700 less 2000 = 16700, total 15000"


def test_tax_lines_still_add_to_the_total() -> None:
    lines = [("Room charges", "10500"), ("GST @ 5%", "525")]
    assert check_bill_total([_bill_page("b1", "11025", lines)], _policy()) == []


def test_page_with_a_disputed_total_is_not_merged_into_the_next_bill() -> None:
    disputed = PageReading(
        page_id="b1",
        kind=DocKind.BILL,
        fields={"total": _review("18700", "b1")},
        bill_lines=[BillLine("Room charges", _val("10500", "b1"))],
    )
    pharmacy = _bill_page("b2", "1200", [("Tab. Cefixime", "700"), ("ORS", "500")])
    assert check_bill_total([disputed, pharmacy], _policy()) == []


def _full_bill_page(
    page_id: str, total: Value, lines: list[tuple[str, str]], **heads: Value
) -> PageReading:
    fields = (
        {
            "bill_date": _val("20/07/2026", page_id),
            "admission_date": _val("17/07/2026", page_id),
            "discharge_date": _val("20/07/2026", page_id),
            "room_rent_per_day": _val("3500", page_id),
            "room_days": _val("3", page_id),
            "hospital_stamp": _val("yes", page_id),
        }
        | heads
        | {"total": total}
    )
    return PageReading(
        page_id=page_id,
        kind=DocKind.BILL,
        fields=fields,
        bill_lines=[BillLine(desc, _val(amount, page_id)) for desc, amount in lines],
    )


def test_correct_two_page_bill_raises_no_flag_at_all() -> None:
    first = _full_bill_page("b1", _abstain("b1"), [("Room charges", "10500"), ("Pharmacy", "8200")])
    # The second page carries only items and the grand total, as long bills do.
    last = _full_bill_page(
        "b2",
        _val("24700", "b2"),
        [("Lab tests", "6000")],
        bill_date=_abstain("b2"),
        admission_date=_abstain("b2"),
        discharge_date=_abstain("b2"),
        room_rent_per_day=_abstain("b2"),
        room_days=_abstain("b2"),
        hospital_stamp=_abstain("b2"),
    )
    assert check_pack([first, last], _policy()) == []


def test_value_missing_from_every_page_of_a_bill_is_still_asked_about() -> None:
    first = _full_bill_page(
        "b1", _abstain("b1"), [("Room charges", "10500")], room_rent_per_day=_abstain("b1")
    )
    last = _full_bill_page(
        "b2", _val("16500", "b2"), [("Pharmacy", "6000")], room_rent_per_day=_abstain("b2")
    )
    flags = check_pack([first, last], _policy())
    assert [(f.page_id, f.field) for f in flags] == [("b1", "room_rent_per_day")]


def test_treatment_on_another_bill_page_is_not_tests_only() -> None:
    first = _full_bill_page("b1", _abstain("b1"), [("Room charges", "10500"), ("Pharmacy", "8200")])
    last = _full_bill_page("b2", _val("24700", "b2"), [("Lab tests", "6000")])
    assert check_investigation_only([first, last], _policy()) == []
    tests_only = _full_bill_page("b1", _val("16500", "b1"), [("Room", "10500"), ("CBC", "6000")])
    [flag] = check_investigation_only([tests_only], _policy())
    assert flag.page_id == "b1"


# --- initial 30-day wait and stays under a day ---


def _stay(adm: str, dis: str, diagnosis: str = "Viral fever") -> PageReading:
    return PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={
            "admission_date": _val(adm, "s1"),
            "discharge_date": _val(dis, "s1"),
            "diagnosis": _val(diagnosis, "s1"),
        },
    )


def test_admission_in_first_30_days_of_cover_is_flagged() -> None:
    flags = check_initial_wait([_stay("20/04/2024", "23/04/2024")], _policy())
    assert [(f.kind, f.group, f.field) for f in flags] == [
        (FlagKind.INITIAL_WAIT, Group.ASK_HOSPITAL, "admission_date")
    ]
    assert "accident" in flags[0].reason
    _assert_reason_concise(flags)


def test_admission_after_30_days_or_after_an_accident_is_not_flagged() -> None:
    assert check_initial_wait([_stay("01/05/2024", "03/05/2024")], _policy()) == []
    accident = _stay("10/04/2024", "12/04/2024", "Fracture of radius after road accident")
    assert check_initial_wait([accident], _policy()) == []


def test_initial_wait_needs_a_read_admission_date() -> None:
    page = _stay("10/04/2024", "12/04/2024")
    page.fields["admission_date"] = _abstain("s1")
    assert check_initial_wait([page], _policy()) == []


def test_same_day_discharge_is_flagged_and_longer_stays_are_not() -> None:
    flags = check_short_stay([_stay("10/06/2024", "10/06/2024")], _policy())
    assert [(f.kind, f.group, f.field) for f in flags] == [
        (FlagKind.SHORT_STAY, Group.ASK_HOSPITAL, "discharge_date")
    ]
    assert "day-care" in flags[0].reason
    _assert_reason_concise(flags)
    assert check_short_stay([_stay("10/06/2024", "11/06/2024")], _policy()) == []
