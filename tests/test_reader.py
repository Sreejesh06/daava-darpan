"""Tests for the dual-read gate, prompts, recording store, and backends."""

from __future__ import annotations

import contextlib
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from daava_darpan.normalize import normalize_amount, normalize_date
from daava_darpan.pipeline import Reader
from daava_darpan.reader import (
    GatedReader,
    MissingRecording,
    PatramBackend,
    RecordingBackend,
    RecordingStore,
    ReplayBackend,
)
from daava_darpan.reader.backends import MAX_NEW_TOKENS, quantization_kwargs, vision_dtype
from daava_darpan.reader.gate import _gate_field, _is_readable
from daava_darpan.reader.prompts import LABELS, SIGNATURE_PROMPT, all_prompts_for, prompts_for
from daava_darpan.schema import FIELDS, DocKind, Status


class FakeBackend:
    """In-memory backend returning canned outputs keyed by prompt_id."""

    def __init__(self, responses: dict[str, str]) -> None:
        self._responses = responses
        self.calls: list[tuple[Path, str]] = []

    def generate(self, image: Path, prompt_id: str, prompt: str) -> str:
        self.calls.append((image, prompt_id))
        if prompt_id == "signature.question.v1" and prompt_id not in self._responses:
            return "Yes."  # pages with a signature get its own question; signed unless set
        return self._responses[prompt_id]


def _make_image(tmp_path: Path, name: str = "page.png", content: bytes = b"fake-png-bytes") -> Path:
    path = tmp_path / name
    path.write_bytes(content)
    return path


def test_prompts_cover_every_kind_and_field() -> None:
    for kind in DocKind:
        prompt_a, prompt_b = prompts_for(kind)
        assert prompt_a.prompt_id == f"{kind.value}.json.v3"
        assert prompt_b.prompt_id == f"{kind.value}.lines.v3"
        assert prompt_a.text != prompt_b.text
        assert prompt_a.text.startswith("Extract the ") and " as JSON." in prompt_a.text
        assert "write exactly unreadable" in prompt_a.text
        for field_name in FIELDS[kind]:
            assert LABELS[field_name] in prompt_a.text
            assert LABELS[field_name] in prompt_b.text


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
                "discharge_summary.json.v3": read_a,
                "discharge_summary.lines.v3": read_b,
                "signature.question.v1": "No.",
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

    # The signature comes from its own question, not from the two reads (None and "yes").
    assert reading.fields["doctor_signature"].status is Status.ACCEPT
    assert reading.fields["doctor_signature"].text == "no"
    assert reading.fields["doctor_signature"].reads == ("No.",)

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
        + '\n```\nIgnored trailing object: {"total": "999"}\n'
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
            "item: Lab Panel | 1200.5",
            "item: Pharmacy | 4600",
        ]
    )
    reader = GatedReader(FakeBackend({"bill.json.v3": read_a, "bill.lines.v3": read_b}))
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
    assert reading.bill_lines[1].amount.text == "1200.50"

    assert reading.bill_lines[2].amount.status is Status.REVIEW
    assert reading.bill_lines[2].amount.text == "4500"
    assert reading.bill_lines[2].amount.page_id == "p2"


def test_garbage_json_causes_every_field_to_abstain(tmp_path: Path) -> None:
    image = _make_image(tmp_path)
    reader = GatedReader(
        FakeBackend(
            {
                "prescription.json.v3": "not json at all {broken",
                "prescription.lines.v3": "prescription_date: 05/04/2025\ndoctor_signature: yes\n",
            }
        )
    )
    reading = reader.read(image, DocKind.PRESCRIPTION, "p3")

    assert set(reading.fields) == set(FIELDS[DocKind.PRESCRIPTION])
    assert reading.fields.pop("doctor_signature").status is Status.ACCEPT  # its own question
    for val in reading.fields.values():
        assert val.status is Status.ABSTAIN
        assert val.text is None
        assert val.page_id == "p3"
        assert val.reads[0] is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("7,01,520.00", "701520"),
        ("7,01,520.50", "701520.50"),
        ("₹ 100.50", "100.50"),
        ("1200.5", "1200.50"),
        ("1200.05", "1200.05"),
        ("1200.0", "1200"),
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
        ("05/06/24", "05/06/2024"),
        ("31/02/2025", None),
        ("2025-04-05", "05/04/2025"),
    ],
)
def test_normalize_date_edge_cases(raw: str, expected: str | None) -> None:
    assert normalize_date(raw) == expected


def test_unparseable_date_and_amount_never_accepted(tmp_path: Path) -> None:
    bad_date = _gate_field("admission_date", " 05/13/2025 ", "05/13/2025", "p1")
    assert bad_date.status is Status.REVIEW
    assert bad_date.text == "05/13/2025"
    assert bad_date.reads == (" 05/13/2025 ", "05/13/2025")

    bad_total = _gate_field("total", " 12.345 ", "12.345", "p1")
    assert bad_total.status is Status.REVIEW
    assert bad_total.text == "12.345"

    one_bad_rent = _gate_field("room_rent_per_day", " Rs. 5,000 ", "five thousand", "p1")
    assert one_bad_rent.status is Status.REVIEW
    assert one_bad_rent.text == "Rs. 5,000"

    image = _make_image(tmp_path)
    reader = GatedReader(
        FakeBackend(
            {
                "bill.json.v3": json.dumps(
                    {
                        "bill_date": "12/04/2025",
                        "admission_date": "05/04/2025",
                        "discharge_date": "12/04/2025",
                        "total": "100",
                        "room_rent_per_day": "50",
                        "room_days": "2",
                        "hospital_stamp": "yes",
                        "bill_lines": [{"description": "Misc", "amount": " 12.345 "}],
                    }
                ),
                "bill.lines.v3": "item: Misc | 12.345\n",
            }
        )
    )
    reading = reader.read(image, DocKind.BILL, "p1")
    assert len(reading.bill_lines) == 1
    assert reading.bill_lines[0].amount.status is Status.REVIEW
    assert reading.bill_lines[0].amount.text == "12.345"


@pytest.mark.parametrize(
    ("field_name", "raw"),
    [
        ("diagnosis", "The text is too blurred to read."),
        ("diagnosis", "<unclear>"),
        ("diagnosis", "Acute <illegible> fever"),
        ("diagnosis", "I can't read this part of the page"),
        ("diagnosis", "I cannot read the handwriting"),
        ("diagnosis", "Image is too blurry"),
        ("diagnosis", "Diagnosis is not legible"),
        ("diagnosis", "The writing is not clear"),
        ("diagnosis", "Unable to determine the diagnosis"),
        ("diagnosis", "I’m unable to see this value"),
        ("diagnosis", "I don't know."),
        ("patient_name", "unreadable"),
        ("total", "<heavy_blur> 45,000"),
        ("admission_date", "<blur>"),
        ("total", "The amount near the bottom of the page is partly hidden by a fold here"),
        ("admission_date", "The date printed at the top right corner has faded too much to see"),
        ("hospital_stamp", "There seems to be a mark at the bottom which might or might not be it"),
    ],
)
def test_model_abstentions_are_not_read(field_name: str, raw: str) -> None:
    gated = _gate_field(field_name, raw, raw, "p1")
    assert gated.status is Status.ABSTAIN
    assert gated.text is None
    assert gated.reads == (raw, raw)


def test_long_text_is_still_read_for_free_text_fields() -> None:
    raw = (
        "Acute viral fever with dehydration and mild thrombocytopenia, "
        "managed conservatively in the general ward"
    )
    gated = _gate_field("diagnosis", raw, raw, "p1")
    assert gated.status is Status.ACCEPT
    assert gated.text == raw


@pytest.mark.parametrize(
    ("raw_a", "raw_b", "status", "text"),
    [
        ("Yes, a round stamp is present", "yes", Status.ACCEPT, "yes"),
        ("Present", "stamped", Status.ACCEPT, "yes"),
        ("not signed", "no", Status.ACCEPT, "no"),
        ("Unsigned", "No signature", Status.ACCEPT, "no"),
        ("not signed", "signed", Status.REVIEW, "no"),
        ("yes", "maybe", Status.REVIEW, "yes"),
        ("faint mark", "yes", Status.REVIEW, "faint mark"),
    ],
)
def test_yes_no_fields_use_shared_normaliser(
    raw_a: str, raw_b: str, status: Status, text: str
) -> None:
    for field_name in ("hospital_stamp", "doctor_signature"):
        gated = _gate_field(field_name, raw_a, raw_b, "p1")
        assert (gated.status, gated.text) == (status, text)
        assert gated.reads == (raw_a, raw_b)


def _bill_reader(a_lines: list[tuple[str, str]], b_lines: list[tuple[str, str]]) -> GatedReader:
    read_a = json.dumps({"bill_lines": [{"description": d, "amount": amt} for d, amt in a_lines]})
    read_b = "".join(f"item: {d} | {amt}\n" for d, amt in b_lines)
    return GatedReader(FakeBackend({"bill.json.v3": read_a, "bill.lines.v3": read_b}))


def test_bill_lines_paired_when_one_read_skips_a_line(tmp_path: Path) -> None:
    a_lines = [("Registration", "500"), ("Room Charges", "8,400"), ("Pharmacy", "1,200.50")]
    reader = _bill_reader(a_lines, a_lines[1:])
    page = reader.read(_make_image(tmp_path), DocKind.BILL, "p1")
    assert [(x.description, x.amount.text, x.amount.status) for x in page.bill_lines] == [
        ("Registration", "500", Status.REVIEW),
        ("Room Charges", "8400", Status.ACCEPT),
        ("Pharmacy", "1200.50", Status.ACCEPT),
    ]
    assert page.bill_lines[0].amount.reads == ("500", None)


def test_bill_lines_paired_by_amount_then_description(tmp_path: Path) -> None:
    reader = _bill_reader(
        [("Room Charges", "8400"), ("Doctor Fees", "3000"), ("Lab Tests", "1500")],
        [("Investigations", "1500"), ("Ward rent", "8400"), ("Doctor Fee", "300")],
    )
    page = reader.read(_make_image(tmp_path), DocKind.BILL, "p1")
    # "Ward rent" is too unlike "Room Charges" to pair on amount; "Investigations" pairs with
    # "Lab Tests" on amount, but different descriptions never make an amount ACCEPT.
    assert [(x.description, x.amount.reads, x.amount.status) for x in page.bill_lines] == [
        ("Room Charges", ("8400", None), Status.REVIEW),
        ("Doctor Fees", ("3000", "300"), Status.REVIEW),
        ("Lab Tests", ("1500", "1500"), Status.REVIEW),
        ("Ward rent", (None, "8400"), Status.REVIEW),
    ]


def test_bill_lines_paired_by_content_and_unparseable_fallback(tmp_path: Path) -> None:
    image = _make_image(tmp_path)

    # Swapped amounts between lines must not match across positions.
    swapped_reader = GatedReader(
        FakeBackend(
            {
                "bill.json.v3": json.dumps(
                    {
                        "bill_lines": [
                            {"description": "Room", "amount": "5000"},
                            {"description": "Surgery", "amount": "2000"},
                        ]
                    }
                ),
                "bill.lines.v3": "\n".join(
                    [
                        "item: Room | 2000",
                        "item: Surgery | 5000",
                        "item: Pharmacy | 750.5",
                    ]
                ),
            }
        )
    )
    swapped = swapped_reader.read(image, DocKind.BILL, "p1")
    assert [(x.description, x.amount.text, x.amount.status) for x in swapped.bill_lines] == [
        ("Room", "5000", Status.REVIEW),
        ("Surgery", "2000", Status.REVIEW),
        ("Pharmacy", "750.50", Status.REVIEW),
    ]
    assert swapped.bill_lines[0].amount.reads == ("5000", "2000")
    assert swapped.bill_lines[2].amount.reads == (None, "750.5")

    # If read A cannot be parsed at all while read B has lines, every B line is REVIEW.
    bad_a_reader = GatedReader(
        FakeBackend(
            {
                "bill.json.v3": "not json {broken",
                "bill.lines.v3": "item: Room | 5000\nitem: Lab | 1,200.50\n",
            }
        )
    )
    bad_a = bad_a_reader.read(image, DocKind.BILL, "p2")
    assert [(x.description, x.amount.text, x.amount.status) for x in bad_a.bill_lines] == [
        ("Room", "5000", Status.REVIEW),
        ("Lab", "1200.50", Status.REVIEW),
    ]

    # If read B has no parseable bill lines while read A has lines, every A line is REVIEW.
    bad_b_reader = GatedReader(
        FakeBackend(
            {
                "bill.json.v3": json.dumps(
                    {"bill_lines": [{"description": "Room", "amount": "5000"}]}
                ),
                "bill.lines.v3": "unparseable output without items",
            }
        )
    )
    bad_b = bad_b_reader.read(image, DocKind.BILL, "p3")
    assert [(x.description, x.amount.text, x.amount.status) for x in bad_b.bill_lines] == [
        ("Room", "5000", Status.REVIEW),
    ]


def test_recording_store_missing_roundtrip_and_last_write_wins(tmp_path: Path) -> None:
    store_path = tmp_path / "recordings.jsonl"
    image = _make_image(tmp_path, content=b"sample-image-payload")
    prompt_text = "Read bill JSON."

    # Missing file loads cleanly as an empty store.
    empty_store = RecordingStore(store_path)
    assert empty_store.get(image, "bill.json.v3", prompt_text) is None

    empty_store.put(image, "bill.json.v3", prompt_text, '{"total": "100"}')
    empty_store.put(image, "bill.json.v3", prompt_text, '{"total": "200"}')

    # Verify JSONL schema on disk.
    lines = [json.loads(line) for line in store_path.read_text(encoding="utf-8").splitlines()]
    expected_sha = hashlib.sha256(b"sample-image-payload").hexdigest()
    expected_prompt_sha = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:12]
    assert len(lines) == 2
    assert lines[0] == {
        "key": f"{expected_sha}:bill.json.v3:{expected_prompt_sha}",
        "prompt_id": "bill.json.v3",
        "prompt_sha256": expected_prompt_sha,
        "image_sha256": expected_sha,
        "output": '{"total": "100"}',
    }

    # In-memory and reloaded stores both return the last write.
    assert empty_store.get(image, "bill.json.v3", prompt_text) == '{"total": "200"}'
    reloaded = RecordingStore(store_path)
    assert reloaded.get(image, "bill.json.v3", prompt_text) == '{"total": "200"}'


def test_replay_backend_hits_and_misses_including_prompt_text(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path / "store.jsonl")
    image = _make_image(tmp_path)
    store.put(image, "prescription.json.v3", "prompt v1", '{"doctor_signature": "yes"}')

    replay = ReplayBackend(store)
    result = replay.generate(image, "prescription.json.v3", "prompt v1")
    assert result == '{"doctor_signature": "yes"}'

    with pytest.raises(MissingRecording) as exc_info:
        replay.generate(image, "prescription.lines.v3", "prompt v1")
    assert isinstance(exc_info.value, KeyError)
    assert exc_info.value.image == image
    assert exc_info.value.prompt_id == "prescription.lines.v3"

    # Same image and prompt_id with different prompt text must miss instead of replaying stale data.
    with pytest.raises(MissingRecording):
        replay.generate(image, "prescription.json.v3", "prompt v2")


def test_recording_backend_calls_inner_once(tmp_path: Path) -> None:
    store_path = tmp_path / "recorded.jsonl"
    image = _make_image(tmp_path)
    inner = FakeBackend({"prescription.json.v3": '{"doctor_signature": "yes"}'})

    recorder = RecordingBackend(inner, RecordingStore(store_path))
    first = recorder.generate(image, "prescription.json.v3", "prompt text")
    second = recorder.generate(image, "prescription.json.v3", "prompt text")

    assert first == second == '{"doctor_signature": "yes"}'
    assert len(inner.calls) == 1

    # Fresh ReplayBackend over the same file reproduces the recorded output without inner.
    replayed = ReplayBackend(RecordingStore(store_path)).generate(
        image, "prescription.json.v3", "prompt text"
    )
    assert replayed == '{"doctor_signature": "yes"}'


def _install_fake_patram(
    monkeypatch: pytest.MonkeyPatch, recorded: dict[str, object], weight_dtype: str
) -> None:
    """Stand-in torch and transformers modules that record what PatramBackend asks of them."""

    class FakeTensor:
        def __init__(self, shape: tuple[int, int]) -> None:
            self.shape = shape

        def __getitem__(self, _slice: object) -> FakeTensor:
            return FakeTensor((1, 2))

    class FakeInputs(dict):
        def to(self, device: object, dtype: object = None) -> FakeInputs:
            recorded["to_args"] = (device, dtype)
            return self

    patch_embedding = types.SimpleNamespace(weight=types.SimpleNamespace(dtype=weight_dtype))

    class FakeModel:
        device = "cuda:0"

        def named_modules(self) -> list[tuple[str, object]]:
            return [("", self), ("model.vision_tower.patch_embedding", patch_embedding)]

        def get_memory_footprint(self) -> int:
            return 4_500_000_000

        def generate(self, **kwargs: object) -> FakeTensor:
            recorded["generate_kwargs"] = kwargs
            return FakeTensor((1, 5))

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, _model_id: str, **_kwargs: object) -> FakeProcessor:
            return cls()

        class tokenizer:  # noqa: N801 - mirrors the attribute name on real processors
            @staticmethod
            def apply_chat_template(messages: list, **kwargs: object) -> str:
                recorded["messages"] = messages
                assert kwargs == {"tokenize": False, "add_generation_prompt": True}
                return "<chat text>"

        def __call__(self, *, text: str, images: list, return_tensors: str) -> FakeInputs:
            recorded["processor_call"] = (text, len(images), return_tensors)
            return FakeInputs({"input_ids": FakeTensor((1, 3))})

        def post_process_image_text_to_text(self, _tokens: object) -> list[str]:
            return [' {"total": "100"} ']

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, _model_id: str, **kwargs: object) -> FakeModel:
            recorded["from_pretrained_kwargs"] = kwargs
            return FakeModel()

    class FakeBnB:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "fake-fp16"
    fake_torch.inference_mode = contextlib.nullcontext
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModelForImageTextToText = FakeAutoModel
    fake_transformers.AutoProcessor = FakeProcessor
    fake_transformers.BitsAndBytesConfig = FakeBnB

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)


def test_patram_backend_uses_float16_for_model_and_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    image = tmp_path / "page.png"
    Image.new("RGB", (4, 4), color="white").save(image)
    recorded: dict[str, object] = {}
    _install_fake_patram(monkeypatch, recorded, "torch.float16")

    backend = PatramBackend(quant="nf4")
    assert backend.last_new_tokens is None
    out = backend.generate(image, "bill.json.v3", "read bill")

    assert out == '{"total": "100"}'
    kwargs = recorded["from_pretrained_kwargs"]
    assert kwargs["torch_dtype"] == "fake-fp16"
    assert kwargs["device_map"] == {"": 0}
    assert kwargs["quantization_config"].kwargs == quantization_kwargs("nf4", "fake-fp16")
    assert backend.load_seconds >= 0
    assert backend.weight_bytes == 4_500_000_000
    assert backend.vision_dtype == "float16"
    assert backend.last_new_tokens == 2
    assert recorded["generate_kwargs"]["max_new_tokens"] == MAX_NEW_TOKENS == 1024
    assert recorded["to_args"] == ("cuda:0", "fake-fp16")
    assert recorded["processor_call"] == ("<chat text>", 1, "pt")
    assert recorded["messages"][0]["content"][0] == {"type": "image"}


@pytest.mark.parametrize(("quant", "dtype"), [("nf4", "torch.uint8"), ("int8", "torch.int8")])
def test_patram_backend_refuses_a_quantised_vision_tower(
    monkeypatch: pytest.MonkeyPatch, quant: str, dtype: str
) -> None:
    _install_fake_patram(monkeypatch, {}, dtype)
    with pytest.raises(RuntimeError, match=f"loaded as {dtype.removeprefix('torch.')}"):
        PatramBackend(quant=quant)


def test_vision_dtype_needs_a_patch_embedding() -> None:
    model = types.SimpleNamespace(named_modules=lambda: [("lm_head", object())])
    with pytest.raises(RuntimeError, match="patch_embedding"):
        vision_dtype(model)


@pytest.mark.parametrize("quant", ["nf4", "int8"])
def test_quantisation_keeps_vision_tower_adapter_and_lm_head_unquantised(quant: str) -> None:
    kwargs = quantization_kwargs(quant, "fp16")
    assert kwargs is not None
    assert kwargs["llm_int8_skip_modules"] == ["vision_tower", "adapter", "lm_head"]
    assert kwargs["load_in_4bit" if quant == "nf4" else "load_in_8bit"] is True
    if quant == "nf4":
        assert (kwargs["bnb_4bit_compute_dtype"], kwargs["bnb_4bit_quant_type"]) == ("fp16", "nf4")


def test_fp16_has_no_quantisation_config() -> None:
    assert quantization_kwargs("fp16", "fp16") is None


def test_recording_backend_stores_new_token_counts(tmp_path: Path) -> None:
    class CountingBackend(FakeBackend):
        last_new_tokens = 37

    image = _make_image(tmp_path)
    store_path = tmp_path / "rec.jsonl"
    inner = CountingBackend({"bill.json.v3": "{}"})
    RecordingBackend(inner, RecordingStore(store_path)).generate(image, "bill.json.v3", "p")
    replay = RecordingStore(store_path)
    replay.get(image, "bill.json.v3", "p")
    assert replay.new_tokens == [37]


def test_patram_backend_raises_import_error_without_transformers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError):
        PatramBackend()


def test_reads_patram_style_keys_abstentions_and_presence_words(tmp_path: Path) -> None:
    image = _make_image(tmp_path)
    read_a = json.dumps(
        {
            "Patient Name": "Priya Specimen",
            "Date of Admission": "06/10/2026",
            "Discharge Date": "08/10/2026",
            "Diagnosis": "Acute Appendicitis",
            "Duration of Symptoms": "3 days",
            "Hospital Stamp Present": "Present",
            "Doctor Signature Present": "I don't know",
            "Past History Lines": ["Nil significant past medical history."],
        }
    )
    read_b = (
        "Patient name: Priya Specimen\n"
        "Admission date: 06/10/2026\n"
        "Discharge date: 08/10/2026\n"
        "Diagnosis: Acute appendicitis\n"
        "Duration of symptoms: 3 days\n"
        "Hospital stamp present (yes or no): yes\n"
        "Doctor signature present (yes or no): yes\n"
        "history: Nil significant past medical history.\n"
    )
    reader = GatedReader(
        FakeBackend(
            {
                "discharge_summary.json.v3": read_a,
                "discharge_summary.lines.v3": read_b,
                "signature.question.v1": "unreadable",
            }
        )
    )
    page = reader.read(image, DocKind.DISCHARGE_SUMMARY, "p1")

    assert all(
        page.fields[name].status is Status.ACCEPT
        for name in ("patient_name", "admission_date", "discharge_date", "diagnosis", "onset")
    )
    assert page.fields["hospital_stamp"].text == "yes"
    assert page.fields["hospital_stamp"].status is Status.ACCEPT
    assert page.fields["doctor_signature"].status is Status.ABSTAIN
    assert [line.status for line in page.history_lines] == [Status.ACCEPT]


def test_bill_items_with_model_chosen_keys(tmp_path: Path) -> None:
    image = _make_image(tmp_path)
    read_a = json.dumps(
        {
            "Total Amount": "Rs. 7,500/- only",
            "Bill Items": [
                {"Particulars": "Room Charges", "Amount (Rs)": "5,000.00"},
                {"Particulars": "Surgery", "Amount (Rs)": "2,500"},
            ],
        }
    )
    read_b = "Total amount: 7500\nitem: Room Charges | 5000\nitem: Surgery | 2500\n"
    reader = GatedReader(FakeBackend({"bill.json.v3": read_a, "bill.lines.v3": read_b}))
    page = reader.read(image, DocKind.BILL, "p2")

    assert (page.fields["total"].text, page.fields["total"].status) == ("7500", Status.ACCEPT)
    assert [(b.description, b.amount.text, b.amount.status) for b in page.bill_lines] == [
        ("Room Charges", "5000", Status.ACCEPT),
        ("Surgery", "2500", Status.ACCEPT),
    ]


@pytest.mark.parametrize(
    "line", ["H/o fall, details not clear", "Etiology unclear, under evaluation"]
)
def test_clinical_not_clear_wording_is_kept_in_history(line: str) -> None:
    assert _is_readable(line)
    assert not _is_readable("not clear", short=True)


def test_phone_photo_saved_sideways_is_turned_upright(tmp_path: Path) -> None:
    from PIL import Image

    from daava_darpan.reader.backends import load_page

    # A portrait page stored as landscape pixels with EXIF orientation 6 ("rotate 90° clockwise
    # to view"), the way many phone cameras save a photo taken upright.
    stored = Image.new("RGB", (400, 300), "white")
    stored.putpixel((0, 0), (255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6
    photo = tmp_path / "photo.jpg"
    stored.save(photo, exif=exif)

    page = load_page(photo)
    assert page.mode == "RGB"
    assert page.size == (300, 400)  # upright: portrait, as the family took it

    plain = tmp_path / "scan.png"
    Image.new("RGB", (300, 400), "white").save(plain)
    assert load_page(plain).size == (300, 400)  # no EXIF: left as is


@pytest.mark.parametrize(
    ("answer", "status", "text"),
    [
        ("No.", Status.ACCEPT, "no"),
        ("Yes, there is a signature in blue ink.", Status.ACCEPT, "yes"),
        ("There is a printed name only; no handwritten signature.", Status.ACCEPT, "no"),
        ("The area is cut off in the photo.", Status.REVIEW, "The area is cut off in the photo."),
        ("unreadable", Status.ABSTAIN, None),
        ("", Status.ABSTAIN, None),
    ],
)
def test_signature_question_alone_decides_the_signature(
    tmp_path: Path, answer: str, status: Status, text: str | None
) -> None:
    backend = FakeBackend(
        {
            "prescription.json.v3": '{"prescription date": "05/04/2025", "signature": "yes"}',
            "prescription.lines.v3": "prescription date: 05/04/2025\ndoctor signature: yes",
            "signature.question.v1": answer,
        }
    )
    value = (
        GatedReader(backend)
        .read(_make_image(tmp_path), DocKind.PRESCRIPTION, "p1")
        .fields["doctor_signature"]
    )
    assert (value.status, value.text, value.reads) == (status, text, (answer,))


def test_signature_question_is_asked_only_of_pages_with_a_signature(tmp_path: Path) -> None:
    image = _make_image(tmp_path)
    backend = FakeBackend({"bill.json.v3": "{}", "bill.lines.v3": ""})
    GatedReader(backend).read(image, DocKind.BILL, "p2")
    assert [prompt_id for _, prompt_id in backend.calls] == ["bill.json.v3", "bill.lines.v3"]
    asked = {kind: [s.prompt_id for s in all_prompts_for(kind)] for kind in DocKind}
    assert SIGNATURE_PROMPT.prompt_id not in asked[DocKind.BILL]
    assert asked[DocKind.PRESCRIPTION][-1] == SIGNATURE_PROMPT.prompt_id
    assert asked[DocKind.DISCHARGE_SUMMARY][-1] == SIGNATURE_PROMPT.prompt_id


def test_json_history_given_as_one_string_is_still_read() -> None:
    from daava_darpan.reader.gate import _parse_json_fields

    raw = json.dumps({"past_history_lines": "Type 2 diabetes for 6 years.\nNo past surgery."})
    _, history, _ = _parse_json_fields(raw, FIELDS[DocKind.DISCHARGE_SUMMARY])
    assert history == ["Type 2 diabetes for 6 years.", "No past surgery."]


def test_json_history_ignores_blank_string_and_non_text_values() -> None:
    from daava_darpan.reader.gate import _parse_json_fields

    for value in ("   ", 7, {"a": "b"}):
        raw = json.dumps({"past_history_lines": value})
        assert _parse_json_fields(raw, FIELDS[DocKind.DISCHARGE_SUMMARY])[1] == []


@pytest.mark.parametrize(
    "line",
    [
        "ECG does not show ischemia",
        "Chest X-ray does not show consolidation",
        "Diet does not include sugar",
    ],
)
def test_clinical_does_not_wording_is_kept(line: str) -> None:
    assert _is_readable(line)


@pytest.mark.parametrize(
    "line",
    [
        "The document does not contain the discharge date. The field is present but blank.",
        "This page does not mention a signature",
    ],
)
def test_document_does_not_contain_is_abstention(line: str) -> None:
    assert not _is_readable(line)
