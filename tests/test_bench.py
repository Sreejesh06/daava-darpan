"""Tests for the public receipt benchmark: parsing, the Tesseract rules, scoring and the CLI."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path

import pytest

from daava_darpan import bench
from daava_darpan.reader import RecordingStore
from daava_darpan.reader.prompts import prompts_for
from daava_darpan.schema import DocKind


@pytest.mark.parametrize(
    ("text", "thousands", "expected"),
    [
        ("9.00", ",", Decimal("9.00")),
        ("RM 1,234.50", ",", Decimal("1234.50")),
        ("$8.20", ",", Decimal("8.20")),
        ("60.000", ".", Decimal("60000")),
        ("Rp 1.250.000", ".", Decimal("1250000")),
        ("60,000", ".", Decimal("60000")),
        ("", ",", None),
        ("unreadable", ",", None),
        ("9.00 and 10.00", ",", None),
    ],
)
def test_money_reads_the_receipts_own_separators(text, thousands, expected) -> None:
    assert bench.money(text, thousands) == expected


def test_field_keys_compare_dates_and_amounts_by_value() -> None:
    assert bench.field_key("total", "RM 9.00", ",") == bench.field_key("total", "9", ",") == "9"
    assert bench.field_key("date", "12-01-19", ",") == bench.field_key("date", "12/01/2019", ",")
    assert bench.field_key("date", "not a date", ",") is None


def test_labels_come_from_each_sets_own_ground_truth() -> None:
    sroie = json.dumps({"gt_parse": {"company": "X", "date": "25/12/2018", "total": "9.00"}})
    assert bench.labels_from("sroie", sroie) == {"date": "25/12/2018", "total": "9.00"}
    no_total = json.dumps({"gt_parse": {"date": "25/12/2018", "total": ""}})
    assert bench.labels_from("sroie", no_total) == {"date": "25/12/2018"}
    cord = json.dumps({"gt_parse": {"total": {"total_price": "60.000", "cashprice": "100.000"}}})
    assert bench.labels_from("cord", cord) == {"total": "60.000"}
    cord_list = json.dumps({"gt_parse": {"total": [{"total_price": "91000"}]}})
    assert bench.labels_from("cord", cord_list) == {"total": "91000"}


def test_tesseract_rules_take_the_first_date_and_the_largest_total() -> None:
    text = (
        "MR D.I.Y. (M) SDN BHD\n"
        "DATE: 14-03-18 10:02\n"
        "SUBTOTAL 33.00\n"
        "GST 6% 1.98\n"
        "TOTAL 34.98\n"
        "TOTAL ROUNDED 35.00\n"
        "CASH 50.00\n"
        "CHANGE 15.00\n"
    )
    assert bench.tesseract_fields(text, ",") == {"date": "14-03-18", "total": "35.00"}
    assert bench.tesseract_fields("no numbers here", ",") == {"date": None, "total": None}


def test_gate_accepts_only_values_both_reads_agree_on() -> None:
    assert bench.gate("total", "RM 9.00", "9", ",") == "RM 9.00"
    assert bench.gate("total", "9.00", "19.00", ",") is None
    assert bench.gate("date", "25/12/2018", None, ",") is None


def _dataset(root: Path, name: str, labels: list[dict]) -> Path:
    data = root / name
    data.mkdir(parents=True)
    with open(data / "labels.jsonl", "w") as fh:
        for i, label in enumerate(labels):
            image = f"{name}_{i:04d}.jpg"
            (data / image).write_bytes(f"{name}-{i}".encode())
            fh.write(json.dumps({"id": image, "image": image, "dataset": name} | label) + "\n")
    return data


def _record(store: RecordingStore, image: Path, read_a: dict, read_b: str) -> None:
    spec_a, spec_b = prompts_for(DocKind.BILL)
    store.put(image, spec_a.prompt_id, spec_a.text, json.dumps(read_a), seconds=10.0)
    store.put(image, spec_b.prompt_id, spec_b.text, read_b, seconds=8.0)


def _tess(path: Path, image: Path, text: str) -> None:
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    with open(path, "a") as fh:
        fh.write(json.dumps({"image_sha256": digest, "text": text, "seconds": 0.5}) + "\n")


def test_cli_scores_every_method_on_both_sets(tmp_path: Path) -> None:
    sroie = _dataset(
        tmp_path,
        "sroie",
        [{"date": "25/12/2018", "total": "9.00"}, {"date": "19/10/2018", "total": "60.30"}],
    )
    cord = _dataset(tmp_path, "cord", [{"total": "60.000"}])
    store = RecordingStore(tmp_path / "rec.jsonl", tag="patram-nf4")
    # Receipt 1: both reads right. Receipt 2: the reads disagree on the total.
    _record(
        store,
        sroie / "sroie_0000.jpg",
        {"bill date": "25-12-2018", "total amount": "RM 9.00"},
        "bill date: 25/12/2018\ntotal amount: 9.00",
    )
    _record(
        store,
        sroie / "sroie_0001.jpg",
        {"bill date": "19/10/2018", "total amount": "60.30"},
        "bill date: 19/10/2018\ntotal amount: 63.00",
    )
    _record(store, cord / "cord_0000.jpg", {"total amount": "60.000"}, "total amount: 60,000")
    tess = tmp_path / "tess.jsonl"
    _tess(tess, sroie / "sroie_0000.jpg", "25/12/2018\nTOTAL 9.00\n")
    _tess(tess, sroie / "sroie_0001.jpg", "19/10/2018\nTOTAL 6O.30\n")  # OCR misread
    _tess(tess, cord / "cord_0000.jpg", "TOTAL 60.000\n")

    out = tmp_path / "results"
    argv = [
        "run",
        "--data",
        str(sroie),
        "--data",
        str(cord),
        "--recordings",
        str(tmp_path / "rec.jsonl"),
    ]
    assert bench.main([*argv, "--tesseract-text", str(tess), "--out", str(out)]) == 0

    metrics = json.loads((out / "metrics.json").read_text())
    scores = metrics["scores"]
    assert metrics["receipts"] == 3
    assert set(metrics["datasets"]) == {"sroie", "cord"}
    assert scores["two reads"]["total"]["accuracy"]["k"] == 2  # disagreement withheld
    assert scores["two reads"]["total"]["given"]["k"] == 2
    assert scores["two reads"]["total"]["accuracy_when_given"]["value"] == 1.0
    assert scores["read A"]["total"]["accuracy"]["k"] == 3
    assert scores["read B"]["total"]["accuracy"]["k"] == 2
    assert scores["two reads"]["date"]["accuracy"]["n"] == 2  # CORD has no date label
    assert scores["Tesseract"]["total"]["accuracy"]["k"] == 2
    assert metrics["seconds_per_receipt"] == {"Tesseract": 0.5, "two reads": 18.0}
    assert "| two reads | 2 of 3" in (out / "metrics.md").read_text()
    assert len((out / "receipts.jsonl").read_text().splitlines()) == 3


def test_replay_without_answers_fails_with_a_message(tmp_path: Path, capsys) -> None:
    sroie = _dataset(tmp_path, "sroie", [{"date": "25/12/2018", "total": "9.00"}])
    tess = tmp_path / "missing.jsonl"
    assert (
        bench.main(
            [
                "run",
                "--data",
                str(sroie),
                "--tesseract-text",
                str(tess),
                "--out",
                str(tmp_path / "o"),
            ]
        )
        == 1
    )
    assert "run with --live" in capsys.readouterr().err
    assert bench.main(["run", "--data", str(sroie), "--out", str(tmp_path / "o")]) == 1


def test_fetch_writes_stored_bytes_and_labels_at_the_pinned_revision(tmp_path, monkeypatch) -> None:
    import sys
    import types

    asked = {}
    png, jpg = b"\x89PNG\r\n\x1a\nrest", b"\xff\xd8\xff\xe0rest"
    cached = tmp_path / "hub-cache.jpg"  # image-folder sets give a path, not bytes
    cached.write_bytes(jpg)

    class Rows(list):
        def cast_column(self, name, feature):
            asked["cast"] = (name, feature.decode)
            return self

    def load_dataset(repo, split, revision):
        asked["load"] = (repo, split, revision)
        truth = {"gt_parse": {"total": {"total_price": "60.000"}}}
        return Rows(
            [
                {"image": {"bytes": png}, "ground_truth": json.dumps(truth)},
                {"image": {"bytes": None, "path": str(cached)}, "ground_truth": '{"gt_parse": {}}'},
            ]
        )

    fake = types.ModuleType("datasets")
    fake.load_dataset = load_dataset
    fake.Image = lambda decode=True: types.SimpleNamespace(decode=decode)
    monkeypatch.setitem(sys.modules, "datasets", fake)

    out = tmp_path / "out"
    assert bench.fetch("cord", out) == 2
    source = bench.SOURCES["cord"]
    assert asked == {"load": (source.repo, "test", source.revision), "cast": ("image", False)}
    assert (out / "cord_0000.png").read_bytes() == png
    assert (out / "cord_0001.jpg").read_bytes() == jpg
    assert bench.load_labels(out) == [
        {"id": "cord_0000.png", "image": "cord_0000.png", "dataset": "cord", "total": "60.000"},
        {"id": "cord_0001.jpg", "image": "cord_0001.jpg", "dataset": "cord"},
    ]
