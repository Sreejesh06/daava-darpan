"""Tests for the dual-read gate, prompts, recording store, and backends."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from daava_darpan.pipeline import Reader
from daava_darpan.reader import (
    GatedReader,
    MissingRecording,
    PatramBackend,
    RecordingBackend,
    RecordingStore,
    ReplayBackend,
)
from daava_darpan.reader.gate import normalize_amount, normalize_date
from daava_darpan.reader.prompts import prompts_for
from daava_darpan.schema import FIELDS, DocKind, Status


class FakeBackend:
    """In-memory backend returning canned outputs keyed by prompt_id."""

    def __init__(self, responses: dict[str, str]) -> None:
        self._responses = responses
        self.calls: list[tuple[Path, str]] = []

    def generate(self, image: Path, prompt_id: str, prompt: str) -> str:
        self.calls.append((image, prompt_id))
        return self._responses[prompt_id]


def _make_image(tmp_path: Path, name: str = "page.png", content: bytes = b"fake-png-bytes") -> Path:
    path = tmp_path / name
    path.write_bytes(content)
    return path


def test_prompts_cover_every_kind_and_field() -> None:
    for kind in DocKind:
        prompt_a, prompt_b = prompts_for(kind)
        assert prompt_a.prompt_id == f"{kind.value}.json.v1"
        assert prompt_b.prompt_id == f"{kind.value}.lines.v1"
        assert prompt_a.text != prompt_b.text
        for field_name in FIELDS[kind]:
            assert field_name in prompt_a.text
            assert field_name in prompt_b.text


def test_discharge_summary_agreement_disagreement_unreadable_and_history(tmp_path: Path) -> None:
    image = _make_image(tmp_path)
    read_a = json.dumps(
        {
            "patient_name": "Sample Patient",
            "admission_date": "05-04-2025",
            "discharge_date": "09.04.2025",
            "diagnosis": "Acute Viral Fever",
            "onset": "4 days",
            "hospital_stamp": "Yes",
            "doctor_signature": None,
            "history_lines": [
                "Known case of hypertension for 5 years",
                "No history of diabetes",
            ],
        }
    )
    read_b = "\n".join(
        [
            "patient_name: sample   patient",
            "admission_date: 5/4/2025",
            "discharge_date: 10/04/2025",
            "diagnosis: acute viral fever",
            "onset: UNREADABLE",
            "hospital_stamp: YES",
            "doctor_signature: yes",
            "history: known case of   hypertension for 5 years",
            "history: H/o seasonal allergy",
        ]
    )
    reader = GatedReader(
        FakeBackend(
            {
                "discharge_summary.json.v1": read_a,
                "discharge_summary.lines.v1": read_b,
            }
        )
    )
    # Conforms structurally to pipeline.Reader.
    assert isinstance(reader, object)
    typed_reader: Reader = reader

    reading = typed_reader.read(image, DocKind.DISCHARGE_SUMMARY, "p1")

    assert reading.page_id == "p1"
    assert reading.kind is DocKind.DISCHARGE_SUMMARY

    # Agreement: text preserves read A's original casing; dates/yes-no normalise.
    assert reading.fields["patient_name"].status is Status.ACCEPT
    assert reading.fields["patient_name"].text == "Sample Patient"
    assert reading.fields["patient_name"].reads == ("Sample Patient", "sample   patient")

    assert reading.fields["admission_date"].status is Status.ACCEPT
    assert reading.fields["admission_date"].text == "05/04/2025"
    assert reading.fields["admission_date"].reads == ("05-04-2025", "5/4/2025")

    assert reading.fields["hospital_stamp"].status is Status.ACCEPT
    assert reading.fields["hospital_stamp"].text == "yes"

    # Disagreement: REVIEW keeping read A's value and both raw reads.
    assert reading.fields["discharge_date"].status is Status.REVIEW
    assert reading.fields["discharge_date"].text == "09/04/2025"
    assert reading.fields["discharge_date"].reads == ("09.04.2025", "10/04/2025")

    # Unreadable in either read -> ABSTAIN with text=None.
    assert reading.fields["onset"].status is Status.ABSTAIN
    assert reading.fields["onset"].text is None
    assert reading.fields["onset"].reads == ("4 days", "UNREADABLE")

    assert reading.fields["doctor_signature"].status is Status.ABSTAIN
    assert reading.fields["doctor_signature"].text is None
    assert reading.fields["doctor_signature"].reads == (None, "yes")

    # History lines: matched -> ACCEPT; only in one read -> REVIEW.
    assert [(h.text, h.status, h.page_id) for h in reading.history_lines] == [
        ("Known case of hypertension for 5 years", Status.ACCEPT, "p1"),
        ("No history of diabetes", Status.REVIEW, "p1"),
        ("H/o seasonal allergy", Status.REVIEW, "p1"),
    ]
    assert all(v.page_id == "p1" for v in reading.fields.values())


def test_bill_fenced_json_amounts_and_bill_lines(tmp_path: Path) -> None:
    image = _make_image(tmp_path)
    read_a = (
        "Extracted bill details:\n"
        "```json\n"
        + json.dumps(
            {
                "bill_date": "12-04-2025",
                "admission_date": "5/4/2025",
                "discharge_date": "12.04.2025",
                "total": "7,01,520.00",
                "room_rent_per_day": "Rs. 1,200",
                "room_days": "7",
                "hospital_stamp": "no",
                "bill_lines": [
                    {"description": "Room Charges", "amount": "₹ 8,400.00"},
                    {"description": "Lab Panel", "amount": "Rs. 1,200.50"},
                    {"description": "Pharmacy", "amount": "4,500"},
                ],
            }
        )
        + "\n```\nIgnored trailing object: {\"total\": \"999\"}\n"
    )
    read_b = "\n".join(
        [
            "bill_date: 12/04/2025",
            "admission_date: 05-04-2025",
            "discharge_date: 12/04/2025",
            "total: ₹ 7,01,520/-",
            "room_rent_per_day: 1200.00",
            "room_days: 7",
            "hospital_stamp: No",
            "item: Room Charges | 8400",
            "item: Lab Panel | Rs. 1,200",
            "item: Pharmacy | 4600",
        ]
    )
    reader = GatedReader(FakeBackend({"bill.json.v1": read_a, "bill.lines.v1": read_b}))
    reading = reader.read(image, DocKind.BILL, "p2")

    assert reading.fields["total"].status is Status.ACCEPT
    assert reading.fields["total"].text == "701520"
    assert reading.fields["room_rent_per_day"].status is Status.ACCEPT
    assert reading.fields["room_rent_per_day"].text == "1200"
    assert reading.fields["admission_date"].text == "05/04/2025"
    assert reading.fields["hospital_stamp"].text == "no"

    assert len(reading.bill_lines) == 3
    assert reading.bill_lines[0].description == "Room Charges"
    assert reading.bill_lines[0].amount.status is Status.ACCEPT
    assert reading.bill_lines[0].amount.text == "8400"
    assert reading.bill_lines[0].amount.page_id == "p2"

    assert reading.bill_lines[1].amount.status is Status.ACCEPT
    assert reading.bill_lines[1].amount.text == "1200"

    assert reading.bill_lines[2].amount.status is Status.REVIEW
    assert reading.bill_lines[2].amount.text == "4500"
    assert reading.bill_lines[2].amount.page_id == "p2"


def test_garbage_json_causes_every_field_to_abstain(tmp_path: Path) -> None:
    image = _make_image(tmp_path)
    reader = GatedReader(
        FakeBackend(
            {
                "prescription.json.v1": "not json at all {broken",
                "prescription.lines.v1": "prescription_date: 05/04/2025\ndoctor_signature: yes\n",
            }
        )
    )
    reading = reader.read(image, DocKind.PRESCRIPTION, "p3")

    assert set(reading.fields) == set(FIELDS[DocKind.PRESCRIPTION])
    for val in reading.fields.values():
        assert val.status is Status.ABSTAIN
        assert val.text is None
        assert val.page_id == "p3"
        assert val.reads[0] is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("7,01,520.00", "701520"),
        ("7,01,520.50", "701520"),
        ("Rs. 1,200", "1200"),
        ("Rs 1,200.00", "1200"),
        ("₹ 1,25,000/-", "125000"),
        ("INR 500", "500"),
        ("3500 only", "3500"),
        ("Rs. 3,500/- only", "3500"),
        ("0.00", "0"),
        ("12.345", None),  # three decimals are not paise; never drop digits silently
        ("not-a-number", None),
    ],
)
def test_normalize_amount_edge_cases(raw: str, expected: str | None) -> None:
    assert normalize_amount(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("05-04-2025", "05/04/2025"),
        ("5/4/2025", "05/04/2025"),
        ("05.04.2025", "05/04/2025"),
        ("31/02/2025", None),
        ("2025-04-05", None),
    ],
)
def test_normalize_date_edge_cases(raw: str, expected: str | None) -> None:
    assert normalize_date(raw) == expected


def test_recording_store_missing_roundtrip_and_last_write_wins(tmp_path: Path) -> None:
    store_path = tmp_path / "recordings.jsonl"
    image = _make_image(tmp_path, content=b"sample-image-payload")

    # Missing file loads cleanly as an empty store.
    empty_store = RecordingStore(store_path)
    assert empty_store.get(image, "bill.json.v1") is None

    empty_store.put(image, "bill.json.v1", '{"total": "100"}')
    empty_store.put(image, "bill.json.v1", '{"total": "200"}')

    # Verify JSONL schema on disk.
    lines = [json.loads(line) for line in store_path.read_text(encoding="utf-8").splitlines()]
    expected_sha = hashlib.sha256(b"sample-image-payload").hexdigest()
    assert len(lines) == 2
    assert lines[0] == {
        "key": f"{expected_sha}:bill.json.v1",
        "prompt_id": "bill.json.v1",
        "image_sha256": expected_sha,
        "output": '{"total": "100"}',
    }

    # In-memory and reloaded stores both return the last write.
    assert empty_store.get(image, "bill.json.v1") == '{"total": "200"}'
    reloaded = RecordingStore(store_path)
    assert reloaded.get(image, "bill.json.v1") == '{"total": "200"}'


def test_replay_backend_hits_and_misses(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path / "store.jsonl")
    image = _make_image(tmp_path)
    store.put(image, "prescription.json.v1", '{"doctor_signature": "yes"}')

    replay = ReplayBackend(store)
    result = replay.generate(image, "prescription.json.v1", "ignored")
    assert result == '{"doctor_signature": "yes"}'

    with pytest.raises(MissingRecording) as exc_info:
        replay.generate(image, "prescription.lines.v1", "ignored")
    assert isinstance(exc_info.value, KeyError)
    assert exc_info.value.image == image
    assert exc_info.value.prompt_id == "prescription.lines.v1"


def test_recording_backend_calls_inner_once(tmp_path: Path) -> None:
    store_path = tmp_path / "recorded.jsonl"
    image = _make_image(tmp_path)
    inner = FakeBackend({"prescription.json.v1": '{"doctor_signature": "yes"}'})

    recorder = RecordingBackend(inner, RecordingStore(store_path))
    first = recorder.generate(image, "prescription.json.v1", "prompt text")
    second = recorder.generate(image, "prescription.json.v1", "prompt text")

    assert first == second == '{"doctor_signature": "yes"}'
    assert len(inner.calls) == 1

    # Fresh ReplayBackend over the same file reproduces the recorded output without inner.
    replayed = ReplayBackend(RecordingStore(store_path)).generate(
        image, "prescription.json.v1", "prompt text"
    )
    assert replayed == '{"doctor_signature": "yes"}'


def test_patram_backend_raises_import_error_without_transformers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError):
        PatramBackend()
