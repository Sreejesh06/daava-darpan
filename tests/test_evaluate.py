"""Tests for pipeline evaluation metrics, bootstrap CIs and CLI behavior."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from daava_darpan import evaluate as ev
from daava_darpan import pipeline, schema
from daava_darpan.reader.backends import MissingRecording


class FakeReader:
    """Truth-backed reader with controllable per-field overrides; ignores image files."""

    def __init__(
        self,
        truths: dict[str, schema.PackTruth],
        overrides: dict[tuple[str, str, str], tuple[str | None, schema.Status]] | None = None,
    ) -> None:
        self.truths = truths
        self.overrides = overrides or {}

    def read(self, image: Path, kind: schema.DocKind, page_id: str) -> schema.PageReading:
        pack_id = image.parent.name
        truth = self.truths[pack_id]
        fields: dict[str, schema.Value] = {}
        for field_name, truth_text in truth.pages.get(page_id, {}).items():
            text, status = self.overrides.get(
                (pack_id, page_id, field_name), (truth_text, schema.Status.ACCEPT)
            )
            fields[field_name] = schema.Value(text=text, status=status, page_id=page_id)
        history = [
            schema.Value(text=line, status=schema.Status.ACCEPT, page_id=page_id)
            for line in truth.history_lines.get(page_id, [])
        ]
        return schema.PageReading(page_id=page_id, kind=kind, fields=fields, history_lines=history)


def _write_pack(
    packs_dir: Path,
    pack_id: str,
    condition: str,
    pages: list[tuple[str, schema.DocKind, dict[str, str]]],
    issues: list[schema.PlantedIssue] | None = None,
    history_lines: dict[str, list[str]] | None = None,
    policy_uin: str = "SAMPLE-HEALTH-001",
) -> schema.PackTruth:
    pack_dir = packs_dir / pack_id
    pack_dir.mkdir(parents=True, exist_ok=True)
    manifest = schema.PackManifest(
        pack_id=pack_id,
        pages=[schema.PageRef(pid, kind, f"{pid}.png") for pid, kind, _ in pages],
        policy_uin=policy_uin,
    )
    truth = schema.PackTruth(
        pack_id=pack_id,
        condition=condition,
        pages={pid: fields for pid, _, fields in pages},
        history_lines=history_lines or {},
        issues=issues or [],
    )
    schema.dump(manifest, pack_dir / "pack.json")
    schema.dump(truth, pack_dir / "truth.json")
    return truth


def test_normalise_dates_amounts_yes_no_and_text() -> None:
    for raw in ("05/04/2024", "5-4-2024", "05.04.2024"):
        assert ev.normalise(raw) == "05/04/2024"
    assert ev.normalise("05/04/2024") != ev.normalise("04/05/2024")
    # Two-digit years are read as 20YY.
    assert ev.normalise("5/4/24") == "05/04/2024"
    assert ev.normalise("2024-04-05") == "05/04/2024"

    for raw in (
        "45000",
        "45,000",
        "45,000.00",
        "Rs. 45,000/-",
        "₹ 45,000",
        "INR 45,000 only",
        "0045000",
    ):
        assert ev.normalise(raw) == "45000"
    assert ev.normalise("1,25,000.50") == "125000.50"
    assert ev.normalise("1200.5") == "1200.50"
    assert ev.normalise("1,25,000.50") != ev.normalise("125000")
    assert ev.normalise("12.345") == "12.345"
    assert ev.normalise("10 days") == "10 days"

    for raw in (
        "yes",
        "YES.",
        "  Present ",
        "Signed",
        "stamped",
        "true",
        "Yes, a stamp is present",
    ):
        assert ev.normalise(raw, "hospital_stamp") == "yes"
    for raw in ("no", "No!", "absent", "Missing", "unsigned", "not stamped", "Not signed"):
        assert ev.normalise(raw, "doctor_signature") == "no"
    # Yes/no mapping applies only to yes/no fields.
    assert ev.normalise("No significant illness", "diagnosis") == "no significant illness"

    assert ev.normalise("  Acute   Fever \n ") == "acute fever"


def test_hand_computed_metrics_and_scalar_vs_non_scalar_matching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t1 = _write_pack(
        tmp_path,
        "pack_01",
        "render",
        [
            (
                "p1",
                schema.DocKind.DISCHARGE_SUMMARY,
                {
                    "admission_date": "05/04/2024",
                    "diagnosis": "Acute Fever",
                    "hospital_stamp": "no",
                },
            ),
            ("p2", schema.DocKind.BILL, {"total": "45000"}),
        ],
        issues=[
            schema.PlantedIssue(schema.FlagKind.MISSING_STAMP, "p1", "hospital_stamp"),
            schema.PlantedIssue(schema.FlagKind.PED_PHRASE, "p1", "history_lines"),
        ],
        history_lines={"p1": ["Known case of hypertension for 5 years"]},
    )
    t2 = _write_pack(
        tmp_path,
        "pack_02",
        "render",
        [
            (
                "p1",
                schema.DocKind.BILL,
                {
                    "admission_date": "10/04/2024",
                    "discharge_date": "14/04/2024",
                    "room_rent_per_day": "5000",
                },
            ),
            ("p2", schema.DocKind.PRESCRIPTION, {"doctor_signature": "yes"}),
        ],
        issues=[schema.PlantedIssue(schema.FlagKind.DATE_MISMATCH, "p1", "discharge_date")],
    )

    overrides = {
        ("pack_01", "p1", "admission_date"): ("5-4-2024", schema.Status.ACCEPT),
        ("pack_01", "p2", "total"): ("Rs. 45,000/-", schema.Status.ACCEPT),
        ("pack_01", "p1", "hospital_stamp"): ("yes", schema.Status.ACCEPT),  # wrong ACCEPT
        ("pack_01", "p1", "diagnosis"): ("acute fever", schema.Status.REVIEW),  # right REVIEW
        ("pack_02", "p1", "discharge_date"): (None, schema.Status.ABSTAIN),  # ABSTAIN
        ("pack_02", "p2", "doctor_signature"): ("no", schema.Status.REVIEW),  # wrong REVIEW
    }
    reader = FakeReader({"pack_01": t1, "pack_02": t2}, overrides=overrides)

    def fake_rule(readings: list[schema.PageReading], _pol: schema.Policy) -> list[schema.Flag]:
        if readings[0].kind == schema.DocKind.DISCHARGE_SUMMARY:
            return [
                schema.Flag(
                    kind=schema.FlagKind.MISSING_STAMP,
                    group=schema.Group.ASK_HOSPITAL,
                    page_id="p1",
                    field="hospital_stamp",
                    evidence="no",
                    reason="Missing hospital stamp.",
                ),
                # Different field label than truth's "history_lines"; non-scalar still matches.
                schema.Flag(
                    kind=schema.FlagKind.PED_PHRASE,
                    group=schema.Group.ASK_HOSPITAL,
                    page_id="p1",
                    field="history",
                    evidence="5 years",
                    reason="History line suggests a pre-existing condition.",
                ),
            ]
        # Scalar field mismatch: admission_date != planted discharge_date, so must NOT match.
        return [
            schema.Flag(
                kind=schema.FlagKind.DATE_MISMATCH,
                group=schema.Group.MISMATCH,
                page_id="p1",
                field="admission_date",
                evidence="10/04/2024",
                reason="Admission dates disagree.",
            )
        ]

    monkeypatch.setattr(pipeline, "ALL_RULES", [fake_rule])
    res = ev.evaluate(tmp_path, reader, n_boot=200, seed=7)
    ov = res["overall"]

    assert ov["n_packs"] == 2
    assert ov["n_clean_packs"] == 0
    assert ov["field_accuracy"]["value"] == pytest.approx(5 / 8)
    assert ov["field_accuracy"]["n"] == 8
    assert ov["coverage"]["value"] == pytest.approx(5 / 8)
    assert ov["coverage"]["n"] == 8
    assert ov["wrong_among_accepted"]["value"] == pytest.approx(1 / 5)
    assert ov["wrong_among_accepted"]["n"] == 5
    assert ov["review_share"]["value"] == pytest.approx(2 / 8)
    assert ov["review_share"]["n"] == 8
    assert ov["abstain_share"]["value"] == pytest.approx(1 / 8)
    assert ov["abstain_share"]["n"] == 8

    assert ov["issue_recall"]["value"] == pytest.approx(2 / 3)
    assert ov["issue_recall"]["n"] == 3
    assert ov["per_kind_recall"]["missing_stamp"]["value"] == pytest.approx(1.0)
    assert ov["per_kind_recall"]["missing_stamp"]["n"] == 1
    assert ov["per_kind_recall"]["ped_phrase"]["value"] == pytest.approx(1.0)
    assert ov["per_kind_recall"]["ped_phrase"]["n"] == 1
    assert ov["per_kind_recall"]["date_mismatch"]["value"] == pytest.approx(0.0)
    assert ov["per_kind_recall"]["date_mismatch"]["n"] == 1

    assert ov["false_flag_pack_rate"] == {"value": None, "lo": None, "hi": None, "n": 0}
    assert ov["cannot_read_rate"] == {"value": None, "lo": None, "hi": None, "n": 0}


def test_bootstrap_ci_bounds_and_seed_determinism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    truths: dict[str, schema.PackTruth] = {}
    overrides: dict[tuple[str, str, str], tuple[str | None, schema.Status]] = {}
    for i in range(6):
        pid = f"pack_{i:02d}"
        truths[pid] = _write_pack(
            tmp_path,
            pid,
            "render",
            [
                (
                    "p1",
                    schema.DocKind.BILL,
                    {"total": str(10000 + i * 1000), "hospital_stamp": "yes"},
                )
            ],
            issues=[schema.PlantedIssue(schema.FlagKind.MISSING_STAMP, "p1", "hospital_stamp")]
            if i < 4
            else [],
        )
        if i % 2 == 0:
            overrides[(pid, "p1", "total")] = ("99999", schema.Status.ACCEPT)
        if i == 5:
            overrides[(pid, "p1", "hospital_stamp")] = (None, schema.Status.ABSTAIN)

    def half_recall_rule(
        readings: list[schema.PageReading], _pol: schema.Policy
    ) -> list[schema.Flag]:
        total = readings[0].fields["total"].text
        if total in {"11000", "13000"}:
            return [
                schema.Flag(
                    kind=schema.FlagKind.MISSING_STAMP,
                    group=schema.Group.ASK_HOSPITAL,
                    page_id="p1",
                    field="hospital_stamp",
                    evidence="no",
                    reason="Missing stamp.",
                )
            ]
        return []

    monkeypatch.setattr(pipeline, "ALL_RULES", [half_recall_rule])
    reader = FakeReader(truths, overrides=overrides)

    r1 = ev.evaluate(tmp_path, reader, n_boot=400, seed=123)
    r2 = ev.evaluate(tmp_path, reader, n_boot=400, seed=123)
    assert r1 == r2

    for key in (
        "field_accuracy",
        "coverage",
        "wrong_among_accepted",
        "review_share",
        "abstain_share",
        "issue_recall",
        "flag_precision",
        "false_flag_pack_rate",
        "cannot_read_rate",
    ):
        rate = r1["overall"][key]
        assert rate["n"] > 0
        assert 0.0 <= rate["lo"] <= rate["value"] <= rate["hi"] <= 1.0


def test_per_condition_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    t_render = _write_pack(
        tmp_path,
        "pack_render",
        "render",
        [("p1", schema.DocKind.BILL, {"total": "20000", "room_days": "2"})],
    )
    t_photo = _write_pack(
        tmp_path,
        "pack_photo",
        "photo",
        [("p1", schema.DocKind.BILL, {"total": "20000", "room_days": "2"})],
    )
    overrides = {
        ("pack_photo", "p1", "total"): (None, schema.Status.ABSTAIN),
        ("pack_photo", "p1", "room_days"): ("5", schema.Status.ACCEPT),
    }
    monkeypatch.setattr(pipeline, "ALL_RULES", [])
    res = ev.evaluate(
        tmp_path,
        FakeReader({"pack_render": t_render, "pack_photo": t_photo}, overrides=overrides),
        n_boot=100,
        seed=0,
    )

    assert sorted(res["by_condition"]) == ["photo", "render"]
    render = res["by_condition"]["render"]
    photo = res["by_condition"]["photo"]

    assert render["field_accuracy"]["value"] == pytest.approx(1.0)
    assert render["abstain_share"]["value"] == pytest.approx(0.0)
    assert photo["field_accuracy"]["value"] == pytest.approx(0.0)
    assert photo["abstain_share"]["value"] == pytest.approx(0.5)
    assert photo["wrong_among_accepted"]["value"] == pytest.approx(1.0)
    assert res["overall"]["field_accuracy"]["value"] == pytest.approx(0.5)
    assert res["overall"]["field_accuracy"]["n"] == 4


def test_clean_pack_false_flags_and_cannot_read_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    truths = {
        "clean_ok": _write_pack(
            tmp_path,
            "clean_ok",
            "photo",
            [("p1", schema.DocKind.PRESCRIPTION, {"doctor_signature": "yes"})],
        ),
        "clean_unreadable": _write_pack(
            tmp_path,
            "clean_unreadable",
            "photo",
            [("p1", schema.DocKind.PRESCRIPTION, {"doctor_signature": "yes"})],
        ),
        "clean_false_alarm": _write_pack(
            tmp_path,
            "clean_false_alarm",
            "photo",
            [("p1", schema.DocKind.PRESCRIPTION, {"doctor_signature": "yes"})],
        ),
        "dirty_pack": _write_pack(
            tmp_path,
            "dirty_pack",
            "photo",
            [("p1", schema.DocKind.PRESCRIPTION, {"doctor_signature": "no"})],
            issues=[
                schema.PlantedIssue(schema.FlagKind.MISSING_SIGNATURE, "p1", "doctor_signature")
            ],
        ),
    }
    overrides = {
        ("clean_unreadable", "p1", "doctor_signature"): (None, schema.Status.ABSTAIN),
        ("clean_false_alarm", "p1", "doctor_signature"): ("no", schema.Status.ACCEPT),
    }

    def sig_rule(readings: list[schema.PageReading], _pol: schema.Policy) -> list[schema.Flag]:
        val = readings[0].fields["doctor_signature"]
        if val.status == schema.Status.ABSTAIN:
            return [
                schema.Flag(
                    kind=schema.FlagKind.UNREADABLE,
                    group=schema.Group.CANNOT_READ,
                    page_id="p1",
                    field="doctor_signature",
                    evidence="",
                    reason="Could not read signature.",
                )
            ]
        if val.text == "no":
            return [
                schema.Flag(
                    kind=schema.FlagKind.MISSING_SIGNATURE,
                    group=schema.Group.ASK_HOSPITAL,
                    page_id="p1",
                    field="doctor_signature",
                    evidence="no",
                    reason="Doctor signature missing.",
                )
            ]
        return []

    monkeypatch.setattr(pipeline, "ALL_RULES", [sig_rule])
    res = ev.evaluate(tmp_path, FakeReader(truths, overrides=overrides), n_boot=200, seed=1)
    ov = res["overall"]

    assert ov["n_clean_packs"] == 3
    assert ov["false_flag_pack_rate"]["value"] == pytest.approx(1 / 3)
    assert ov["false_flag_pack_rate"]["n"] == 3
    assert ov["cannot_read_rate"]["value"] == pytest.approx(1 / 3)
    assert ov["cannot_read_rate"]["n"] == 3


def test_flag_precision_across_all_packs_and_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    truths = {
        "dirty_pack": _write_pack(
            tmp_path,
            "dirty_pack",
            "render",
            [("p1", schema.DocKind.BILL, {"total": "10000", "hospital_stamp": "no"})],
            issues=[schema.PlantedIssue(schema.FlagKind.MISSING_STAMP, "p1", "hospital_stamp")],
        ),
        "clean_pack": _write_pack(
            tmp_path,
            "clean_pack",
            "render",
            [("p1", schema.DocKind.BILL, {"total": "20000", "hospital_stamp": "yes"})],
        ),
    }

    def mixed_flags_rule(
        readings: list[schema.PageReading], _pol: schema.Policy
    ) -> list[schema.Flag]:
        if readings[0].fields["total"].text == "10000":
            return [
                schema.Flag(
                    kind=schema.FlagKind.MISSING_STAMP,
                    group=schema.Group.ASK_HOSPITAL,
                    page_id="p1",
                    field="hospital_stamp",
                    evidence="no",
                    reason="Stamp missing.",
                ),
                schema.Flag(
                    kind=schema.FlagKind.DATE_MISMATCH,
                    group=schema.Group.MISMATCH,
                    page_id="p1",
                    field="bill_date",
                    evidence="x",
                    reason="Spurious date mismatch.",
                ),
                schema.Flag(
                    kind=schema.FlagKind.UNREADABLE,
                    group=schema.Group.CANNOT_READ,
                    page_id="p1",
                    field="room_days",
                    evidence="",
                    reason="Unreadable.",
                ),
            ]
        return [
            schema.Flag(
                kind=schema.FlagKind.MISSING_STAMP,
                group=schema.Group.ASK_HOSPITAL,
                page_id="p1",
                field="hospital_stamp",
                evidence="no",
                reason="False alarm on clean pack.",
            ),
            schema.Flag(
                kind=schema.FlagKind.UNREADABLE,
                group=schema.Group.CANNOT_READ,
                page_id="p1",
                field="total",
                evidence="",
                reason="Unreadable.",
            ),
        ]

    monkeypatch.setattr(pipeline, "ALL_RULES", [mixed_flags_rule])
    res = ev.evaluate(tmp_path, FakeReader(truths), n_boot=200, seed=5)
    prec = res["overall"]["flag_precision"]

    # 3 non-CANNOT_READ flags across dirty + clean packs; 1 matches planted (kind, page_id).
    assert prec["n"] == 3
    assert prec["value"] == pytest.approx(1 / 3)
    assert 0.0 <= prec["lo"] <= prec["value"] <= prec["hi"] <= 1.0
    assert "| flag_precision |" in ev.format_markdown(res)


def test_bootstrap_resamples_paired_photo_packs_by_base_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "ALL_RULES", [])

    paired_dir = tmp_path / "paired"
    paired_truths: dict[str, schema.PackTruth] = {}
    paired_overrides: dict[tuple[str, str, str], tuple[str | None, schema.Status]] = {}
    for base in ("case_a", "case_b"):
        paired_truths[base] = _write_pack(
            paired_dir, base, "render", [("p1", schema.DocKind.BILL, {"total": "5000"})]
        )
        photo_id = f"{base}_photo"
        paired_truths[photo_id] = _write_pack(
            paired_dir, photo_id, "photo", [("p1", schema.DocKind.BILL, {"total": "5000"})]
        )
        paired_overrides[(photo_id, "p1", "total")] = ("9999", schema.Status.ACCEPT)

    # Every base cluster has exactly 1/2 correct (render=1/1, _photo=0/1), so resampling by
    # base id must yield 0.5 on every draw (lo == hi == 0.5).
    paired_res = ev.evaluate(
        paired_dir, FakeReader(paired_truths, overrides=paired_overrides), n_boot=300, seed=42
    )
    acc = paired_res["overall"]["field_accuracy"]
    assert acc["value"] == pytest.approx(0.5)
    assert acc["lo"] == pytest.approx(0.5)
    assert acc["hi"] == pytest.approx(0.5)

    # Without shared base ids, the same per-pack scores resample independently so the CI widens.
    unpaired_dir = tmp_path / "unpaired"
    unpaired_truths: dict[str, schema.PackTruth] = {}
    unpaired_overrides: dict[tuple[str, str, str], tuple[str | None, schema.Status]] = {}
    for idx in range(4):
        pid = f"solo_{idx}"
        unpaired_truths[pid] = _write_pack(
            unpaired_dir, pid, "render", [("p1", schema.DocKind.BILL, {"total": "5000"})]
        )
        if idx % 2 == 1:
            unpaired_overrides[(pid, "p1", "total")] = ("9999", schema.Status.ACCEPT)
    unpaired_res = ev.evaluate(
        unpaired_dir,
        FakeReader(unpaired_truths, overrides=unpaired_overrides),
        n_boot=300,
        seed=42,
    )
    unpaired_acc = unpaired_res["overall"]["field_accuracy"]
    assert unpaired_acc["value"] == pytest.approx(0.5)
    assert unpaired_acc["lo"] < 0.5 < unpaired_acc["hi"]


def test_format_replay_miss_uses_missing_recording_attributes() -> None:
    exc = MissingRecording(Path("data/packs/p1/page.png"), "bill.json.v1")
    msg = ev._format_replay_miss(exc)
    assert "data/packs/p1/page.png" in msg
    assert "bill.json.v1" in msg
    assert "--live" in msg


def test_boundary_validation_and_judge_pack_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "ALL_RULES", [])

    with pytest.raises(FileNotFoundError):
        ev.evaluate(tmp_path / "does_not_exist", FakeReader({}))

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no packs"):
        ev.evaluate(empty, FakeReader({}))

    with pytest.raises(ValueError, match="n_boot"):
        ev.evaluate(empty, FakeReader({}), n_boot=0)

    # Judge-only pack (pack.json without truth.json) is skipped when valid packs exist.
    judge_dir = tmp_path / "judge_only"
    judge_dir.mkdir()
    schema.dump(
        schema.PackManifest(
            pack_id="judge_only",
            pages=[schema.PageRef("p1", schema.DocKind.BILL, "p1.png")],
            policy_uin="SAMPLE-HEALTH-001",
        ),
        judge_dir / "pack.json",
    )
    t = _write_pack(
        tmp_path,
        "valid_pack",
        "render",
        [("p1", schema.DocKind.BILL, {"total": "5000"})],
    )
    # All fields abstain -> wrong_among_accepted has n=0 and value=None (never 0.0).
    reader = FakeReader(
        {"valid_pack": t}, overrides={("valid_pack", "p1", "total"): (None, schema.Status.ABSTAIN)}
    )
    res = ev.evaluate(tmp_path, reader, n_boot=50, seed=0)
    assert res["n_packs"] == 1
    assert res["overall"]["wrong_among_accepted"] == {
        "value": None,
        "lo": None,
        "hi": None,
        "n": 0,
    }
    with pytest.raises(FileNotFoundError):
        ev.evaluate(tmp_path, reader, policy_dir=empty, n_boot=50, seed=0)

    # Pack ID mismatch between manifest and truth raises instead of silently scoring wrong pack.
    bad_dir = tmp_path / "bad_pack"
    bad_dir.mkdir()
    schema.dump(schema.PackManifest("id_a", [], "SAMPLE-HEALTH-001"), bad_dir / "pack.json")
    schema.dump(schema.PackTruth("id_b", "render", {}, {}, []), bad_dir / "truth.json")
    with pytest.raises(ValueError, match="pack_id mismatch"):
        ev.evaluate(tmp_path, reader, n_boot=50, seed=0)


def test_cli_replay_live_and_replay_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    packs_dir = tmp_path / "packs"
    out_dir = tmp_path / "results"
    rec_path = tmp_path / "recordings" / "patram.jsonl"

    t = _write_pack(
        packs_dir,
        "pack_01",
        "render",
        [("p1", schema.DocKind.BILL, {"total": "15000", "hospital_stamp": "yes"})],
    )
    monkeypatch.setattr(pipeline, "ALL_RULES", [])

    class FakeReplayMiss(KeyError):
        def __init__(self, image: Path, prompt_id: str) -> None:
            super().__init__(image, prompt_id)
            self.image = image
            self.prompt_id = prompt_id

    calls: list[str] = []
    should_miss = {"flag": False}

    fake_reader_mod = types.ModuleType("daava_darpan.reader")

    class RecordingStore:
        def __init__(self, path: Path, tag: str | None = None) -> None:
            self.path = path
            self.seconds: list[float] = []
            calls.append(f"store:{path}:{tag}")

    class ReplayBackend:
        def __init__(self, store: RecordingStore) -> None:
            self.store = store
            calls.append("replay")

    class PatramBackend:
        def __init__(self, quant: str) -> None:
            calls.append(f"patram:{quant}")

    class RecordingBackend:
        def __init__(self, backend: PatramBackend, store: RecordingStore) -> None:
            self.backend = backend
            self.store = store
            calls.append("recording")

    class GatedReader:
        def __init__(self, backend: object) -> None:
            self.backend = backend
            self._inner = FakeReader({"pack_01": t})

        def read(self, image: Path, kind: schema.DocKind, page_id: str) -> schema.PageReading:
            if should_miss["flag"]:
                raise FakeReplayMiss(image, "bill_fields_v1")
            return self._inner.read(image, kind, page_id)

    fake_reader_mod.RecordingStore = RecordingStore
    fake_reader_mod.ReplayBackend = ReplayBackend
    fake_reader_mod.PatramBackend = PatramBackend
    fake_reader_mod.RecordingBackend = RecordingBackend
    fake_reader_mod.GatedReader = GatedReader
    fake_reader_mod.MissingRecording = FakeReplayMiss
    monkeypatch.setitem(sys.modules, "daava_darpan.reader", fake_reader_mod)

    # Default replay mode writes metrics.json and metrics.md and prints table.
    rc = ev.main(["--packs", str(packs_dir), "--recordings", str(rec_path), "--out", str(out_dir)])
    assert rc == 0
    assert calls == [f"store:{rec_path}:None", "replay"]
    captured = capsys.readouterr()
    assert "| Metric |" in captured.out
    assert "field_accuracy" in captured.out

    metrics_json = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    metrics_md = (out_dir / "metrics.md").read_text(encoding="utf-8")
    assert metrics_json["overall"]["field_accuracy"]["value"] == pytest.approx(1.0)
    assert metrics_md == captured.out

    # --live wraps PatramBackend in RecordingBackend.
    calls.clear()
    rc = ev.main(
        [
            "--packs",
            str(packs_dir),
            "--recordings",
            str(rec_path),
            "--live",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert calls == [f"store:{rec_path}:patram-nf4", "patram:nf4", "recording"]

    # Replay miss exits non-zero with clear message naming image and prompt id.
    should_miss["flag"] = True
    rc = ev.main(["--packs", str(packs_dir), "--recordings", str(rec_path), "--out", str(out_dir)])
    assert rc != 0
    err = capsys.readouterr().err
    assert "p1.png" in err
    assert "bill_fields_v1" in err
