"""Agreement between the two reads: text keys, history pairing, bill descriptions, read choice."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from daava_darpan.reader import GatedReader
from daava_darpan.reader.gate import _gate_field, _gate_history
from daava_darpan.schema import FIELDS, DocKind, Status


class PromptLog:
    """Backend returning canned outputs and recording which prompt ids were asked."""

    def __init__(self, responses: dict[str, str]) -> None:
        self._responses = responses
        self.asked: list[str] = []

    def generate(self, image: Path, prompt_id: str, prompt: str) -> str:
        self.asked.append(prompt_id)
        if prompt_id == "signature.question.v1" and prompt_id not in self._responses:
            return "Yes."  # pages with a signature get its own question; signed unless set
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
    assert backend.asked == ["discharge_summary.json.v3", "signature.question.v1", "bill.json.v3"]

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
    assert backend.asked == ["discharge_summary.lines.v3", "signature.question.v1", "bill.lines.v3"]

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
    assert backend.asked == [
        "discharge_summary.json.v3",
        "discharge_summary.lines.v3",
        "signature.question.v1",
    ]

    reader, backend = _reader("ab")
    page = reader.read(tmp_path / "x.png", DocKind.DISCHARGE_SUMMARY, "p1")
    assert backend.asked == [
        "discharge_summary.json.v3",
        "discharge_summary.lines.v3",
        "signature.question.v1",
    ]
    assert page.fields["patient_name"].status is Status.REVIEW
    assert page.fields["onset"].status is Status.ACCEPT


@pytest.mark.parametrize("reads", ["", "ba", "c", "abc", "A"])
def test_unknown_read_choice_is_rejected(reads: str) -> None:
    with pytest.raises(ValueError, match="reads"):
        GatedReader(PromptLog({}), reads=reads)


# Labels exactly as the generated pages print them (see synth/render.py).
_PRINTED_DISCHARGE_A = {
    "Patient Name": "Sample Patient",
    "Admission Date": "05/04/2025",
    "Discharge Date": "09/04/2025",
    "Primary Diagnosis": "Acute Appendicitis",
    "Duration / Onset": "3 days",
    "Hospital Seal / Stamp": "yes",
    "Doctor Signature": "yes",
    "Past History": ["K/C/O HTN since 5 years"],
}
_PRINTED_BILL_A = {
    "Patient Name": "Sample Patient",
    "Bill Date": "09/04/2025",
    "Admission Date": "05/04/2025",
    "Discharge Date": "09/04/2025",
    "Room Rent / Day": "₹3,500",
    "Room Days": "4",
    "Itemized Charges": [
        {"S.No": 1, "Particulars": "Room Charges", "Amount (INR)": "₹14,000"},
        {"S.No": 2, "Particulars": "Pharmacy", "Amount (INR)": "₹2,500"},
    ],
    "TOTAL BILL AMOUNT": "₹16,500",
    "Hospital Seal / Stamp": "yes",
}
_PRINTED_PRESCRIPTION_A = {
    "Patient Name": "Sample Patient",
    "Prescription Date": "09/04/2025",
    "Doctor Signature": "yes",
}


def _printed_lines(read_a: dict, items: list[tuple[str, str]] = ()) -> str:
    lines = [f"{k}: {v}" for k, v in read_a.items() if isinstance(v, str)]
    lines += [f"history: {h}" for h in read_a.get("Past History", [])]
    return "\n".join(lines + [f"item: {d} | {a}" for d, a in items])


@pytest.mark.parametrize(
    ("kind", "read_a", "items"),
    [
        (DocKind.DISCHARGE_SUMMARY, _PRINTED_DISCHARGE_A, []),
        (DocKind.BILL, _PRINTED_BILL_A, [("Room Charges", "₹14,000"), ("Pharmacy", "₹2,500")]),
        (DocKind.PRESCRIPTION, _PRINTED_PRESCRIPTION_A, []),
    ],
)
def test_printed_labels_map_to_every_field(
    tmp_path: Path, kind: DocKind, read_a: dict, items: list[tuple[str, str]]
) -> None:
    backend = PromptLog(
        {
            f"{kind.value}.json.v3": json.dumps(read_a, ensure_ascii=False),
            f"{kind.value}.lines.v3": _printed_lines(read_a, items),
        }
    )
    reader = GatedReader(backend)
    page = reader.read(tmp_path / "page.png", kind, "p1")

    assert {name: v.status for name, v in page.fields.items()} == {
        name: Status.ACCEPT for name in FIELDS[kind]
    }
    assert reader.unmapped_keys == set()
    if kind is DocKind.DISCHARGE_SUMMARY:
        assert page.fields["diagnosis"].text == "Acute Appendicitis"
        assert page.fields["onset"].text == "3 days"
        assert [(h.text, h.status) for h in page.history_lines] == [
            ("K/C/O HTN since 5 years", Status.ACCEPT)
        ]
    if kind is DocKind.BILL:
        assert page.fields["total"].text == "16500"
        assert page.fields["room_rent_per_day"].text == "3500"
        assert [(b.description, b.description_status, b.amount.text, b.amount.status)
                for b in page.bill_lines] == [
            ("Room Charges", Status.ACCEPT, "14000", Status.ACCEPT),
            ("Pharmacy", Status.ACCEPT, "2500", Status.ACCEPT),
        ]  # fmt: skip


def test_unmapped_keys_collect_unknown_read_a_keys_but_not_serial_numbers(tmp_path: Path) -> None:
    read_a = {"S.No": 1, "Ward": "General", "Total Bill Amount": "500", "Remarks": "Paid"}
    backend = PromptLog({"bill.json.v3": json.dumps(read_a), "bill.lines.v3": "total: 500"})
    reader = GatedReader(backend)
    reader.read(tmp_path / "page.png", DocKind.BILL, "p1")
    assert reader.unmapped_keys == {"Ward", "Remarks"}


_CARD_ABSTENTIONS = (
    "The document does not contain the applicant's date of birth. The field is present but blank.",
    "The document does not contain the patient's diagnosis. The field is present but blank.",
    "The field is blank.",
    "Diagnosis is not mentioned in the document.",
    "Not stated on the page",
)


@pytest.mark.parametrize("sentence", _CARD_ABSTENTIONS)
@pytest.mark.parametrize("field_name", ["patient_name", "diagnosis", "onset", "admission_date"])
def test_model_card_abstention_sentences_are_never_accepted(field_name: str, sentence: str) -> None:
    gated = _gate_field(field_name, sentence, sentence, "p1")
    assert gated.status is not Status.ACCEPT
    assert gated.text is None


@pytest.mark.parametrize(
    "line",
    [
        "No history of diabetes",
        "K/C/O HTN, not on regular medication",
        "Patient does not smoke",
        "etiology not clear",
        "Allergy status not mentioned by patient",
    ],
)
def test_clinical_history_wording_is_still_read(line: str) -> None:
    gated = _gate_history([line], [line], "p1")
    assert [(v.text, v.status) for v in gated] == [(line, Status.ACCEPT)]
    assert _gate_field("diagnosis", line, line, "p1").status is Status.ACCEPT
