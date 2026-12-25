"""Tests for the fictional packs typed onto a published discharge card."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from daava_darpan.evaluate import OracleReader
from daava_darpan.pipeline import check_pack
from daava_darpan.policy import policy_for
from daava_darpan.schema import load_manifest
from daava_darpan.synth import forms


@pytest.fixture(scope="module")
def packs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("rf")
    card = root / "card.png"
    Image.new("RGB", forms.CARD_SIZE, "white").save(card)
    forms.build(card, root / "packs")
    return root / "packs"


def test_every_case_is_written_with_its_pages(packs: Path) -> None:
    assert sorted(p.name for p in packs.iterdir()) == [c.case_id for c in forms.CASES]
    manifest = load_manifest(packs / "rf05" / "pack.json")
    assert [p.page_id for p in manifest.pages] == [
        "p1_discharge_summary",
        "p2_bill",
        "p3_bill",
    ]
    for ref in manifest.pages:
        assert (packs / "rf05" / ref.image).is_file()


@pytest.mark.parametrize("case", forms.CASES, ids=lambda c: c.case_id)
def test_answer_key_raises_exactly_the_expected_issues(packs: Path, case: forms.Case) -> None:
    pack = packs / case.case_id
    manifest = load_manifest(pack / "pack.json")
    reader = OracleReader()
    readings = [reader.read(pack / ref.image, ref.kind, ref.page_id) for ref in manifest.pages]
    flags = check_pack(readings, policy_for(manifest.policy_uin))
    raised = sorted((f.kind, f.page_id, f.field) for f in flags)
    assert raised == sorted(case.expected), case.note


def test_card_of_the_wrong_size_is_refused(tmp_path: Path) -> None:
    card = tmp_path / "card.png"
    Image.new("RGB", (100, 100), "white").save(card)
    with pytest.raises(ValueError, match="150 dpi"):
        forms.build(card, tmp_path / "out")


def test_bill_items_add_up_unless_the_case_plants_a_mismatch() -> None:
    for case in forms.CASES:
        charges = sum(a for d, a in case.bill.lines if not d.startswith("Less"))
        less = sum(a for d, a in case.bill.lines if d.startswith("Less"))
        wrong = any(k.value == "bill_total_mismatch" for k, _, _ in case.expected)
        assert (charges - less != case.bill.total) == wrong, case.case_id
