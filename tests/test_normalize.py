"""Tests for shared yes/no, date and amount normalisation."""

from __future__ import annotations

from datetime import date

import pytest

from daava_darpan import normalize
from daava_darpan.normalize import (
    TWO_DIGIT_YEAR_PIVOT,
    normalize_amount,
    normalize_date,
    normalize_yesno,
)


@pytest.mark.parametrize(
    "raw",
    [
        "no",
        "No.",
        "absent",
        "Not present",
        "missing",
        "false",
        "not signed",
        "Unsigned",
        "not stamped",
        "No stamp",
        "without stamp",
        "no signature",
        "No, absent",
        "Absent at the bottom",
        "Stamp: no",
        "Not available",
        "Signature: not present",
    ],
)
def test_normalize_yesno_no(raw: str) -> None:
    assert normalize_yesno(raw) == "no"


@pytest.mark.parametrize(
    "raw",
    [
        "yes",
        "YES.",
        " Present ",
        "true",
        "available",
        "Signed",
        "stamped",
        "Yes, present",
        "Yes, a round stamp is present",
        "Present at bottom right",
        "Signed by the treating doctor",
        "Stamped in blue ink",
        "Hospital stamp present",
        "Seal present",
        "Signed? Yes",
        "Present, not faded",
    ],
)
def test_normalize_yesno_yes(raw: str) -> None:
    assert normalize_yesno(raw) == "yes"


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "maybe",
        "Dr. A. Sample",
        "45000",
        "nothing",
        "notary",
        "Not sure",
        "not applicable",
        "Not visible on the page",
        "not seen",
        "Can't say",
        "Not sure, maybe present",
    ],
)
def test_normalize_yesno_unknown(raw: str) -> None:
    assert normalize_yesno(raw) is None


@pytest.mark.parametrize(
    ("raw", "signature", "stamp"),
    [
        ("Signature present but stamp missing", "yes", "no"),
        ("Stamp present, signature absent", "no", "yes"),
        ("Signed by the doctor; no seal", "yes", "no"),
        ("Hospital seal present while the doctor has not signed", "no", "yes"),
        ("Stamp: yes, Signature: no", "no", "yes"),
        ("Signature present but not sure about the stamp", "yes", None),
        ("Signature present but stamp unclear", "yes", None),
    ],
)
def test_normalize_yesno_reads_the_clause_naming_the_field(
    raw: str, signature: str | None, stamp: str | None
) -> None:
    assert normalize_yesno(raw, field="doctor_signature") == signature
    assert normalize_yesno(raw, field="hospital_stamp") == stamp


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("Signature, yes", "yes"), ("Signature: present", "yes"), ("Present, not faded", "yes"),
     ("No, absent", "no"), ("Not sure, maybe present", None)],
)  # fmt: skip
def test_normalize_yesno_with_field_falls_back_to_the_whole_answer(
    raw: str, expected: str | None
) -> None:
    assert normalize_yesno(raw, field="doctor_signature") == expected


def test_normalize_yesno_without_field_keeps_the_last_answer_word() -> None:
    assert normalize_yesno("Signature present but stamp missing") == "no"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("12/03/2025", "12/03/2025"),
        ("2025-03-12", "12/03/2025"),
        ("12-Mar-2025", "12/03/2025"),
        ("12 March 2025", "12/03/2025"),
        ("12th March 2025", "12/03/2025"),
        ("1st Sept 2025", "01/09/2025"),
        ("Mar 12, 2025", "12/03/2025"),
        ("March 12th, 2025", "12/03/2025"),
        ("12.06.2024", "12/06/2024"),
        ("12/03/25", "12/03/2025"),
        ("12-Mar-25", "12/03/2025"),
        ("12.06.2024 10:30 AM", "12/06/2024"),
        ("12/06/2024, 22:15", "12/06/2024"),
        ("12/03/2025 10.30 AM", "12/03/2025"),
        ("12/03/2025 14:30 hrs", "12/03/2025"),
        ("2025-03-12T10:30", "12/03/2025"),
        ("2025-03-12T10:30:45", "12/03/2025"),
        ("09/03/2025 12:00 AM", "09/03/2025"),
        ("12/03/99", "12/03/1999"),
        ("12-Mar-99", "12/03/1999"),
        ("12. 06.24", "12/06/2024"),
        ("31/02/2025", None),
        ("2025-02-30", None),
        ("12 Marchy 2025", None),
        ("12/03/202", None),
        ("10 days", None),
        ("", None),
    ],
)
def test_normalize_date_formats(raw: str, expected: str | None) -> None:
    assert normalize_date(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("01/01/26", "01/01/2026"), ("01/01/27", "01/01/2027"), ("01/01/28", "01/01/1928")],
)
def test_two_digit_year_pivots_on_a_fixed_year(raw: str, expected: str) -> None:
    assert TWO_DIGIT_YEAR_PIVOT == 27
    assert normalize_date(raw) == expected


def test_two_digit_year_does_not_depend_on_todays_date(monkeypatch: pytest.MonkeyPatch) -> None:
    class LaterDate(date):
        @classmethod
        def today(cls) -> date:
            return date(2031, 6, 1)

    monkeypatch.setattr(normalize, "date", LaterDate)
    assert normalize_date("01/01/28") == "01/01/1928"
    assert normalize_date("01/01/27") == "01/01/2027"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("₹ 3,500/day", "3500"),
        ("Rs. 3,500 per day", "3500"),
        ("INR 1,25,000.50 only", "125000.50"),
        ("Rs.3500/-", "3500"),
        ("₹3,500 / day", "3500"),
        ("1200.00", "1200"),
        ("3500 per", None),
    ],
)
def test_normalize_amount_suffixes(raw: str, expected: str | None) -> None:
    assert normalize_amount(raw) == expected
