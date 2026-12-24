"""Agreement between the two reads: text keys, history pairing, bill descriptions, read choice."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from daava_darpan.reader import GatedReader
from daava_darpan.reader.gate import _gate_field, _gate_history
from daava_darpan.schema import DocKind, Status


class PromptLog:
    """Backend returning canned outputs and recording which prompt ids were asked."""

    def __init__(self, responses: dict[str, str]) -> None:
        self._responses = responses
        self.asked: list[str] = []

    def generate(self, image: Path, prompt_id: str, prompt: str) -> str:
        self.asked.append(prompt_id)
        return self._responses[prompt_id]


@pytest.mark.parametrize(
    ("field_name", "raw_a", "raw_b"),
    [
        ("onset", "3 years", "3 yrs"),
        ("onset", "2 months", "2 mos."),
        ("onset", "6 weeks", "6wks"),
        ("onset", "1 year", "1 yr"),
        ("diagnosis", "Acute viral fever.", "acute  viral fever"),
        ("diagnosis", "Type-2 Diabetes Mellitus", "Type 2 diabetes mellitus"),
    ],
)
def test_text_fields_agree_on_the_canonical_key(field_name: str, raw_a: str, raw_b: str) -> None:
    gated = _gate_field(field_name, raw_a, raw_b, "p1")
    assert (gated.status, gated.text, gated.reads) == (Status.ACCEPT, raw_a, (raw_a, raw_b))


@pytest.mark.parametrize(
    ("raw_a", "raw_b"),
    [("3 years", "3 months"), ("3 years", "8 years"), ("Type 1 diabetes", "Type 2 diabetes")],
)
def test_text_fields_that_differ_in_meaning_stay_in_review(raw_a: str, raw_b: str) -> None:
    assert _gate_field("onset", raw_a, raw_b, "p1").status is Status.REVIEW


def test_history_lines_agree_despite_punctuation_and_abbreviation() -> None:
    gated = _gate_history(
        ["K/C/O DM since 10 years.", "H/o HTN x 5 yrs"],
        ["H/O HTN x 5 years", "K/C/O DM since 10 years"],
        "p1",
    )
    assert [(v.text, v.status, v.reads) for v in gated] == [
        (
            "K/C/O DM since 10 years.",
            Status.ACCEPT,
            ("K/C/O DM since 10 years.", "K/C/O DM since 10 years"),
        ),
        ("H/o HTN x 5 yrs", Status.ACCEPT, ("H/o HTN x 5 yrs", "H/O HTN x 5 years")),
    ]


def test_near_identical_history_lines_pair_into_one_review_value() -> None:
    gated = _gate_history(
        ["K/C/O DM since 10 years", "No known drug allergies"],
        ["K/C/O DM since 18 years", "Appendicectomy in 2015"],
        "p1",
    )
    assert [(v.text, v.status, v.reads) for v in gated] == [
        (
            "K/C/O DM since 10 years",
            Status.REVIEW,
            ("K/C/O DM since 10 years", "K/C/O DM since 18 years"),
        ),
        ("No known drug allergies", Status.REVIEW, ("No known drug allergies", None)),
        ("Appendicectomy in 2015", Status.REVIEW, (None, "Appendicectomy in 2015")),
    ]


def test_exact_history_match_wins_over_an_earlier_near_match() -> None:
    gated = _gate_history(
        ["K/C/O DM since 10 years", "K/C/O DM since 18 years"],
        ["K/C/O DM since 18 years", "K/C/O DM since 10 years"],
        "p1",
    )
    assert [v.status for v in gated] == [Status.ACCEPT, Status.ACCEPT]
    assert [v.reads[0] == v.reads[1] for v in gated] == [True, True]


def _bill_page(tmp_path: Path, a_lines: list[tuple[str, str]], b_lines: list[tuple[str, str]]):
    read_a = json.dumps({"bill_lines": [{"description": d, "amount": amt} for d, amt in a_lines]})
    read_b = "".join(f"item: {d} | {amt}\n" for d, amt in b_lines)
    image = tmp_path / "page.png"
    image.write_bytes(b"fake")
    reader = GatedReader(PromptLog({"bill.json.v3": read_a, "bill.lines.v3": read_b}))
    return reader.read(image, DocKind.BILL, "p1")


def test_unrelated_lines_with_the_same_amount_are_not_accepted(tmp_path: Path) -> None:
    page = _bill_page(
        tmp_path,
        [("Room Rent", "8000"), ("Pharmacy", "3000"), ("X-Ray Chest", "500")],
        [("Room Rent", "8000"), ("Pharmacy", "3000"), ("Consultation", "500")],
    )
    rows = [(b.description, b.amount.text, b.amount.status) for b in page.bill_lines]
    assert rows == [
        ("Room Rent", "8000", Status.ACCEPT),
        ("Pharmacy", "3000", Status.ACCEPT),
        ("X-Ray Chest", "500", Status.REVIEW),
        ("Consultation", "500", Status.REVIEW),
    ]


def test_amount_only_pair_with_different_descriptions_stays_in_review(tmp_path: Path) -> None:
    page = _bill_page(tmp_path, [("Lab Tests", "1500")], [("Investigations", "1500")])
    assert len(page.bill_lines) == 1
    line = page.bill_lines[0]
    assert (line.amount.text, line.amount.status, line.amount.reads) == (
        "1500",
        Status.REVIEW,
        ("1500", "1500"),
    )
    assert line.description_status is Status.REVIEW


def test_amount_only_pair_when_one_read_has_no_description(tmp_path: Path) -> None:
    page = _bill_page(tmp_path, [("", "1500")], [("Investigations", "1500")])
    assert len(page.bill_lines) == 1
    line = page.bill_lines[0]
    assert (line.description, line.description_status) == ("Investigations", Status.REVIEW)
    assert line.amount.status is Status.REVIEW


def test_bill_description_status(tmp_path: Path) -> None:
    page = _bill_page(
        tmp_path,
        [("Room Charges", "8400"), ("CT Charges", "4000"), ("Registration", "500")],
        [("room charges.", "8400"), ("OT Charges", "4000")],
    )
    rows = [(b.description, b.description_status, b.amount.status) for b in page.bill_lines]
    assert rows == [
        ("Room Charges", Status.ACCEPT, Status.ACCEPT),
        ("CT Charges", Status.REVIEW, Status.ACCEPT),
        ("Registration", Status.REVIEW, Status.REVIEW),
    ]


_DISCHARGE_A = json.dumps(
    {
        "patient_name": "Sample Patient",
        "admission_date": "05-04-2025",
        "onset": "3 yrs",
        "hospital_stamp": "yes",
        "history_lines": ["K/C/O DM since 10 years."],
    }
)
_DISCHARGE_B = (
    "patient_name: Other Name\ndischarge_date: 09/04/2025\nonset: 3 years\nhistory: H/o asthma\n"
)
_BILL_A = json.dumps(
    {"total": "Rs. 500", "bill_lines": [{"description": "Registration", "amount": "500"}]}
)
_BILL_B = "total: 900\nitem: Pharmacy | 900\n"


def _reader(reads: str) -> tuple[GatedReader, PromptLog]:
    backend = PromptLog(
        {
            "discharge_summary.json.v3": _DISCHARGE_A,
            "discharge_summary.lines.v3": _DISCHARGE_B,
            "bill.json.v3": _BILL_A,
            "bill.lines.v3": _BILL_B,
        }
    )
    return GatedReader(backend, reads=reads), backend


def test_read_a_only_gates_read_a_against_itself(tmp_path: Path) -> None:
    reader, backend = _reader("a")
    page = reader.read(tmp_path / "x.png", DocKind.DISCHARGE_SUMMARY, "p1")
    bill = reader.read(tmp_path / "y.png", DocKind.BILL, "p2")
    assert backend.asked == ["discharge_summary.json.v3", "bill.json.v3"]

    fields = {name: (v.text, v.status) for name, v in page.fields.items()}
    assert fields["patient_name"] == ("Sample Patient", Status.ACCEPT)
    assert fields["admission_date"] == ("05/04/2025", Status.ACCEPT)
    assert fields["onset"] == ("3 yrs", Status.ACCEPT)
    assert fields["hospital_stamp"] == ("yes", Status.ACCEPT)
    assert fields["discharge_date"] == (None, Status.ABSTAIN)
    assert page.fields["admission_date"].reads == ("05-04-2025", "05-04-2025")
    assert [(h.text, h.status) for h in page.history_lines] == [
        ("K/C/O DM since 10 years.", Status.ACCEPT)
    ]

    assert (bill.fields["total"].text, bill.fields["total"].status) == ("500", Status.ACCEPT)
    assert [(b.description, b.description_status, b.amount.text, b.amount.status) for b in
            bill.bill_lines] == [("Registration", Status.ACCEPT, "500", Status.ACCEPT)]  # fmt: skip


def test_read_b_only_gates_read_b_against_itself(tmp_path: Path) -> None:
    reader, backend = _reader("b")
    page = reader.read(tmp_path / "x.png", DocKind.DISCHARGE_SUMMARY, "p1")
    bill = reader.read(tmp_path / "y.png", DocKind.BILL, "p2")
    assert backend.asked == ["discharge_summary.lines.v3", "bill.lines.v3"]

    assert page.fields["patient_name"].text == "Other Name"
    assert page.fields["patient_name"].status is Status.ACCEPT
    assert page.fields["discharge_date"].text == "09/04/2025"
    assert page.fields["admission_date"].status is Status.ABSTAIN
    assert [(h.text, h.status) for h in page.history_lines] == [("H/o asthma", Status.ACCEPT)]
    assert [(b.description, b.amount.text, b.amount.status) for b in bill.bill_lines] == [
        ("Pharmacy", "900", Status.ACCEPT)
    ]


def test_both_reads_by_default(tmp_path: Path) -> None:
    backend = PromptLog({"discharge_summary.json.v3": "{}", "discharge_summary.lines.v3": ""})
    GatedReader(backend).read(tmp_path / "x.png", DocKind.DISCHARGE_SUMMARY, "p1")
    assert backend.asked == ["discharge_summary.json.v3", "discharge_summary.lines.v3"]

    reader, backend = _reader("ab")
    page = reader.read(tmp_path / "x.png", DocKind.DISCHARGE_SUMMARY, "p1")
    assert backend.asked == ["discharge_summary.json.v3", "discharge_summary.lines.v3"]
    assert page.fields["patient_name"].status is Status.REVIEW
    assert page.fields["onset"].status is Status.ACCEPT


@pytest.mark.parametrize("reads", ["", "ba", "c", "abc", "A"])
def test_unknown_read_choice_is_rejected(reads: str) -> None:
    with pytest.raises(ValueError, match="reads"):
        GatedReader(PromptLog({}), reads=reads)
