"""Tests for synthetic hospital claim pack generation, rendering, degradation, and CLI."""

from __future__ import annotations

import random
import re
import subprocess
import sys
from collections import Counter
from datetime import timedelta
from pathlib import Path

import pytest
from PIL import Image

from daava_darpan.pipeline import check_pack
from daava_darpan.policy import policy_for
from daava_darpan.rules.dates import months_between
from daava_darpan.schema import (
    FIELDS,
    BillLine,
    DocKind,
    FlagKind,
    Group,
    PageReading,
    Status,
    Value,
    load_manifest,
    load_truth,
)
from daava_darpan.synth import generate
from daava_darpan.synth.content import (
    DECLARED_HTN_POLICY_UIN,
    DECLARED_HTN_WINDOW,
    MORATORIUM_POLICY_UIN,
    PLANTABLE_KINDS,
    POLICY_START,
    POLICY_UIN,
    POLICY_UINS,
    STANDARD,
    Wording,
    build_clean_pack,
    format_inr,
    parse_date,
    plant_bill_total_mismatch,
    plant_date_mismatch,
    plant_investigation_only,
    plant_missing_signature,
    plant_missing_stamp,
    plant_onset_before_policy,
    plant_ped_phrase,
    plant_room_rent_over_limit,
)
from daava_darpan.synth.degrade import simulate_photo
from daava_darpan.synth.heldout import HELDOUT
from daava_darpan.synth.render import PAGE_HEIGHT, PAGE_WIDTH, render_page

DATE_RE = re.compile(r"^\d{2}/\d{2}/\d{4}$")


def test_format_inr_indian_grouping() -> None:
    assert format_inr(0) == "₹ 0"
    assert format_inr(500) == "₹ 500"
    assert format_inr(3500) == "₹ 3,500"
    assert format_inr(42500) == "₹ 42,500"
    assert format_inr(125000) == "₹ 1,25,000"
    assert format_inr(1234567) == "₹ 12,34,567"
    with pytest.raises(ValueError):
        format_inr(-1)


def test_clean_pack_matches_sample_policy() -> None:
    policy = policy_for("SAMPLE-HEALTH-001")
    policy_start = parse_date(policy.start_date)
    rng = random.Random(101)

    for i in range(10):
        pack = build_clean_pack(f"clean_{i}", rng, include_prescription=(i % 2 == 0))
        summary = pack.page_of(DocKind.DISCHARGE_SUMMARY)
        bill = pack.page_of(DocKind.BILL)
        rx = pack.page_of(DocKind.PRESCRIPTION)
        assert summary is not None and bill is not None

        admit = parse_date(summary.fields["admission_date"])
        discharge = parse_date(summary.fields["discharge_date"])
        assert admit >= policy_start + timedelta(days=30)
        assert discharge > admit
        assert bill.fields["admission_date"] == summary.fields["admission_date"]
        assert bill.fields["discharge_date"] == summary.fields["discharge_date"]
        assert bill.fields["bill_date"] == summary.fields["discharge_date"]
        assert int(bill.fields["room_rent_per_day"]) <= (policy.room_rent_limit_per_day or 0)
        assert int(bill.fields["total"]) == sum(amt for _, amt in bill.bill_lines)
        assert summary.fields["hospital_stamp"] == "yes"
        assert summary.fields["doctor_signature"] == "yes"
        assert bill.fields["hospital_stamp"] == "yes"
        if rx is not None:
            assert rx.fields["prescription_date"] == summary.fields["discharge_date"]
            assert rx.fields["doctor_signature"] == "yes"


def test_issue_mutators_and_composition() -> None:
    rng = random.Random(42)

    pack = build_clean_pack("p_ped", rng)
    before = len(pack.page_of(DocKind.DISCHARGE_SUMMARY).history_lines)  # type: ignore[union-attr]
    issue = plant_ped_phrase(pack, rng)
    assert issue.kind is FlagKind.PED_PHRASE
    assert issue.field == "history_lines"
    assert len(pack.page_of(DocKind.DISCHARGE_SUMMARY).history_lines) == before + 1  # type: ignore[union-attr]

    pack = build_clean_pack("p_onset", rng, include_prescription=False)
    issue = plant_onset_before_policy(pack, rng)
    assert issue.kind is FlagKind.ONSET_BEFORE_POLICY
    assert issue.field == "onset"
    summary_fields = pack.page_of(DocKind.DISCHARGE_SUMMARY).fields  # type: ignore[union-attr]
    assert summary_fields["onset"] in STANDARD.old_onsets
    assert summary_fields["diagnosis"] in STANDARD.chronic_diagnoses  # never an acute illness

    # Date mismatch on bill when no prescription is present.
    pack_no_rx = build_clean_pack("p_date_bill", rng, include_prescription=False)
    orig_admit = parse_date(pack_no_rx.page_of(DocKind.BILL).fields["admission_date"])  # type: ignore[union-attr]
    issue = plant_date_mismatch(pack_no_rx, rng)
    assert issue.kind is FlagKind.DATE_MISMATCH
    assert issue.field == "admission_date"
    new_admit = parse_date(pack_no_rx.page_of(DocKind.BILL).fields["admission_date"])  # type: ignore[union-attr]
    assert abs((new_admit - orig_admit).days) == 1

    # The older-prescription branch of an onset plant dates it before policy start.
    saw_rx_mismatch = False
    for seed in range(30):
        p = build_clean_pack("p_date_rx", random.Random(seed), include_prescription=True)
        iss = plant_onset_before_policy(p, random.Random(seed))
        if iss.field == "prescription_date":
            assert iss.kind is FlagKind.ONSET_BEFORE_POLICY
            rx_date = parse_date(p.page_of(DocKind.PRESCRIPTION).fields["prescription_date"])  # type: ignore[union-attr]
            assert rx_date < POLICY_START
            saw_rx_mismatch = True
            break
    assert saw_rx_mismatch

    pack = build_clean_pack("p_stamp_sig", rng, include_prescription=True)
    stamp_issue = plant_missing_stamp(pack, rng)
    sig_issue = plant_missing_signature(pack, rng)
    assert stamp_issue.field == "hospital_stamp"
    assert sig_issue.field == "doctor_signature"
    stamp_page = next(p for p in pack.pages if p.page_id == stamp_issue.page_id)
    sig_page = next(p for p in pack.pages if p.page_id == sig_issue.page_id)
    assert stamp_page.fields["hospital_stamp"] == "no"
    assert sig_page.fields["doctor_signature"] == "no"

    # Room rent + investigation only keep total consistent until bill total mismatch is planted.
    pack = build_clean_pack("p_bill_combo", rng)
    bill = pack.page_of(DocKind.BILL)
    assert bill is not None
    r_issue = plant_room_rent_over_limit(pack, rng)
    assert r_issue.field == "room_rent_per_day"
    assert bill.fields["room_rent_per_day"] == "7500"
    assert int(bill.fields["total"]) == sum(amt for _, amt in bill.bill_lines)

    inv_issue = plant_investigation_only(pack, rng)
    assert inv_issue.field == "bill_lines"
    assert int(bill.fields["total"]) == sum(amt for _, amt in bill.bill_lines)
    assert bill.bill_lines[0][1] == 7500 * int(bill.fields["room_days"])

    tot_issue = plant_bill_total_mismatch(pack, rng)
    assert tot_issue.field == "total"
    assert int(bill.fields["total"]) != sum(amt for _, amt in bill.bill_lines)
    assert int(bill.fields["total"]) > 0


def test_determinism_identical_truth_and_image_bytes(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    generate(dir_a, n=4, seed=13, simulated_photo=True)
    generate(dir_b, n=4, seed=13, simulated_photo=True)

    files_a = sorted(p.relative_to(dir_a) for p in dir_a.rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(dir_b) for p in dir_b.rglob("*") if p.is_file())
    assert files_a == files_b
    assert len(files_a) > 0
    for rel in files_a:
        assert (dir_a / rel).read_bytes() == (dir_b / rel).read_bytes(), f"mismatch in {rel}"


def test_generate_24_packs_coverage_schema_and_images(tmp_path: Path) -> None:
    truths = generate(tmp_path, n=24, seed=7)
    assert len(truths) == 24

    clean_count = 0
    issue_counts: Counter[FlagKind] = Counter()

    for truth_obj in truths:
        pack_dir = tmp_path / truth_obj.pack_id
        manifest = load_manifest(pack_dir / "pack.json")
        truth = load_truth(pack_dir / "truth.json")

        assert manifest.pack_id == truth.pack_id
        assert manifest.policy_uin in POLICY_UINS
        assert truth.condition == "render"

        kind_by_page = {ref.page_id: ref.kind for ref in manifest.pages}
        assert set(kind_by_page) == set(truth.pages)

        for ref in manifest.pages:
            img_path = pack_dir / ref.image
            assert img_path.exists()
            with Image.open(img_path) as im:
                assert im.size == (PAGE_WIDTH, PAGE_HEIGHT)
                assert im.mode == "RGB"

            fields = truth.pages[ref.page_id]
            assert set(fields) == set(FIELDS[ref.kind])
            for fname, val in fields.items():
                if fname.endswith("_date"):
                    assert DATE_RE.match(val), f"bad date {fname}={val!r}"
                elif fname in ("total", "room_rent_per_day", "room_days"):
                    assert val.isdigit(), f"truth amount must be digits only: {fname}={val!r}"
                elif fname in ("hospital_stamp", "doctor_signature"):
                    assert val in ("yes", "no")

        if truth.clean:
            clean_count += 1
            assert truth.issues == []
        else:
            assert 1 <= len(truth.issues) <= 3
            assert len({iss.kind for iss in truth.issues}) == len(truth.issues)
            for iss in truth.issues:
                assert iss.page_id in kind_by_page
                allowed_fields = set(FIELDS[kind_by_page[iss.page_id]]) | {
                    "history_lines",
                    "bill_lines",
                }
                assert iss.field in allowed_fields
                issue_counts[iss.kind] += 1

    assert clean_count == 8
    assert issue_counts[FlagKind.UNREADABLE] == 0
    for kind in PLANTABLE_KINDS:
        assert issue_counts[kind] >= 3, f"{kind.value} planted only {issue_counts[kind]} times"


def test_render_stamp_and_signature_reflect_truth() -> None:
    pack = build_clean_pack("p_visual", random.Random(5), include_prescription=False)
    summary = pack.page_of(DocKind.DISCHARGE_SUMMARY)
    assert summary is not None

    with_both = render_page(summary, seed=9)
    summary.fields["hospital_stamp"] = "no"
    summary.fields["doctor_signature"] = "no"
    without_both = render_page(summary, seed=9)

    assert with_both.size == (PAGE_WIDTH, PAGE_HEIGHT)
    assert with_both.tobytes() != without_both.tobytes()


def test_simulate_photo_and_extra_packs(tmp_path: Path) -> None:
    pack = build_clean_pack("p_deg", random.Random(2), include_prescription=False)
    img = render_page(pack.pages[0], seed=3)
    d1 = simulate_photo(img, random.Random(99))
    d2 = simulate_photo(img, random.Random(99))
    assert d1.size == (PAGE_WIDTH, PAGE_HEIGHT)
    assert d1.mode == "RGB"
    assert d1.tobytes() == d2.tobytes()
    assert d1.tobytes() != img.tobytes()

    truths = generate(tmp_path, n=3, seed=7, simulated_photo=True)
    assert len(truths) == 6
    renders = [t for t in truths if t.condition == "render"]
    photos = [t for t in truths if t.condition == "simulated_photo"]
    assert len(renders) == 3 and len(photos) == 3
    for r, p in zip(renders, photos, strict=True):
        assert p.pack_id == f"{r.pack_id}_photo"
        assert p.pages == r.pages
        assert p.history_lines == r.history_lines
        assert p.issues == r.issues
        loaded = load_truth(tmp_path / p.pack_id / "truth.json")
        assert loaded.condition == "simulated_photo"


def test_cli_runs_into_tmp_path(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_packs"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "daava_darpan.synth",
            "--out",
            str(out_dir),
            "--n",
            "6",
            "--seed",
            "7",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line for line in proc.stdout.strip().splitlines() if line]
    assert len(lines) == 1
    assert "packs=6" in lines[0]
    assert "ped_phrase=" in lines[0]
    assert len(list(out_dir.glob("*/pack.json"))) == 6


def test_validation_guards(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        generate(tmp_path, n=0, seed=1)
    with pytest.raises(ValueError):
        generate(tmp_path, n=24, seed=1, clean_share=0.95)
    pack = build_clean_pack("p_bad", random.Random(1), include_prescription=False)
    del pack.pages[0].fields["onset"]
    with pytest.raises(ValueError):
        render_page(pack.pages[0], seed=1)


def _perfect_readings(pack) -> list[PageReading]:
    def val(text: str, page_id: str) -> Value:
        return Value(text, Status.ACCEPT, page_id)

    return [
        PageReading(
            page_id=p.page_id,
            kind=p.kind,
            fields={k: val(v, p.page_id) for k, v in p.fields.items()},
            history_lines=[val(h, p.page_id) for h in p.history_lines],
            bill_lines=[BillLine(d, val(str(a), p.page_id)) for d, a in p.bill_lines],
        )
        for p in pack.pages
    ]


def test_extra_policies_match_the_generator() -> None:
    moratorium = policy_for(MORATORIUM_POLICY_UIN)
    declared = policy_for(DECLARED_HTN_POLICY_UIN)
    assert moratorium.first_inception_date == "01/04/2017"
    assert declared.first_inception_date == "01/04/2021"
    assert declared.declared_conditions == ("htn",)
    start = parse_date(declared.first_inception_date)
    lo, hi = DECLARED_HTN_WINDOW
    assert months_between(start, lo) >= declared.ped_waiting_months
    assert months_between(start, hi) < 60


@pytest.mark.parametrize("uin", POLICY_UINS)
def test_clean_packs_raise_no_actionable_flag_under_every_policy(uin: str) -> None:
    policy = policy_for(uin)
    saw_htn_line = saw_info = False
    for seed in range(40):
        pack = build_clean_pack("p", random.Random(seed), policy_uin=uin)
        assert pack.policy_uin == uin
        lines = pack.page_of(DocKind.DISCHARGE_SUMMARY).history_lines  # type: ignore[union-attr]
        saw_htn_line |= any(line.startswith("K/C/O HTN") for line in lines)
        assert sum("HTN" in line for line in lines) <= 1  # never "K/C/O HTN" and "N/K/C/O HTN"
        flags = check_pack(_perfect_readings(pack), policy)
        assert all(f.group is Group.INFO for f in flags), (seed, lines, flags)
        saw_info |= bool(flags)
    assert saw_htn_line is (uin == DECLARED_HTN_POLICY_UIN)
    # Past 60 months of cover a long-standing condition is shown as information only.
    assert saw_info is (uin == MORATORIUM_POLICY_UIN)


def test_ped_plant_follows_the_policy_cover() -> None:
    lo, hi = DECLARED_HTN_WINDOW
    seen: set[str] = set()
    for seed in range(40):
        pack = build_clean_pack("p", random.Random(seed), policy_uin=DECLARED_HTN_POLICY_UIN)
        admit = parse_date(pack.pages[0].fields["admission_date"])
        issue = plant_ped_phrase(pack, random.Random(seed))
        seen.add(pack.policy_uin)
        # Undeclared past the wait under 003; moved to 001 where 003 would only inform.
        assert pack.policy_uin == (DECLARED_HTN_POLICY_UIN if lo <= admit < hi else POLICY_UIN)
        if pack.policy_uin == DECLARED_HTN_POLICY_UIN:
            assert pack.pages[0].history_lines[-1] in STANDARD.ped_phrases  # never hypertension
        flags = check_pack(_perfect_readings(pack), policy_for(pack.policy_uin))
        actionable = [(f.kind, f.page_id) for f in flags if f.group is not Group.INFO]
        assert (issue.kind, issue.page_id) in actionable, (seed, flags)
    assert seen == {POLICY_UIN, DECLARED_HTN_POLICY_UIN}


def _heldout_strings() -> set[str]:
    sets = [s for lines in HELDOUT.clean_history_sets for s in lines]
    return {
        *sets,
        *HELDOUT.clean_onsets,
        *HELDOUT.ped_phrases,
        *HELDOUT.htn_phrases,
        HELDOUT.declared_htn_line,
        *HELDOUT.chronic_diagnoses,
        *HELDOUT.old_onsets,
    }


def test_heldout_wording_is_used_by_no_rule_test_and_none_of_the_standard_set() -> None:
    assert isinstance(HELDOUT, Wording)
    tests_dir = Path(__file__).parent
    rule_tests = " ".join(p.read_text(encoding="utf-8") for p in tests_dir.glob("test_rules*.py"))
    standard = {
        *(s for lines in STANDARD.clean_history_sets for s in lines),
        *STANDARD.ped_phrases,
        *STANDARD.htn_phrases,
        *STANDARD.chronic_diagnoses,
        *STANDARD.old_onsets,
        *STANDARD.clean_onsets,
    }
    for text in _heldout_strings():
        assert text not in rule_tests, text
        assert text not in standard, text


def test_generate_heldout_writes_only_heldout_history(tmp_path: Path) -> None:
    truths = generate(tmp_path, n=24, seed=3, heldout=True)
    allowed = _heldout_strings()
    lines = {h for t in truths for hs in t.history_lines.values() for h in hs}
    assert lines and lines <= allowed
    onsets = {t.pages["p1_discharge_summary"]["onset"] for t in truths}
    assert onsets <= allowed


def test_generated_packs_use_every_policy_and_clean_history_lines(tmp_path: Path) -> None:
    truths = generate(tmp_path, n=24, seed=7)
    uins = {load_manifest(tmp_path / t.pack_id / "pack.json").policy_uin for t in truths}
    assert uins == set(POLICY_UINS)
    lines = [h for t in truths for hs in t.history_lines.values() for h in hs]
    for expected in ("No known comorbidities.", "N/K/C/O DM/HTN.", "K/C/O HTN"):
        assert any(line.startswith(expected) for line in lines), expected
    assert any(" years male" in line or " years female" in line for line in lines)


def test_printed_date_styles_normalise_back_to_truth() -> None:
    from datetime import date

    from daava_darpan.normalize import normalize_date
    from daava_darpan.synth.render import DATE_STYLES

    for style in DATE_STYLES:
        assert normalize_date(date(2025, 3, 9).strftime(style)) == "09/03/2025", style


def test_policies_ship_inside_the_package() -> None:
    from importlib.resources import files

    for uin in ("SAMPLE-HEALTH-001", "SAMPLE-HEALTH-002", "SAMPLE-HEALTH-003"):
        assert files("daava_darpan").joinpath(f"policies/{uin}.yaml").is_file()


def test_cli_clean_share_sets_clean_pack_count_and_is_validated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from daava_darpan.synth.__main__ import main

    out_dir = tmp_path / "packs"
    assert main(["--out", str(out_dir), "--n", "8", "--seed", "3", "--clean-share", "0.75"]) == 0
    truths = [load_truth(p) for p in out_dir.glob("*/truth.json")]
    assert len(truths) == 8
    assert sum(t.clean for t in truths) == 6

    for bad in ("1.5", "-0.1"):
        with pytest.raises(SystemExit) as exc:
            main(["--out", str(tmp_path / "bad"), "--n", "4", "--clean-share", bad])
        assert exc.value.code == 2
        assert "clean_share must be in [0, 1]" in capsys.readouterr().err
