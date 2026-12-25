from pathlib import Path

from test_end_to_end import _write_oracle_recordings

from daava_darpan.policy import policy_for
from daava_darpan.reader import RecordingStore
from daava_darpan.report import main, render_report
from daava_darpan.rules import ACCURACY_NOTE
from daava_darpan.schema import DocKind, Flag, FlagKind, Group, PageRef
from daava_darpan.synth import generate

POLICY = policy_for("SAMPLE-HEALTH-001")
PAGES = [
    PageRef("p1", DocKind.DISCHARGE_SUMMARY, "p1_discharge_summary.png"),
    PageRef("p2", DocKind.BILL, "p2_bill.png"),
]


def _flag(kind, group, page="p1", evidence="K/C/O DM since 2019", clause=None, reason="Do X."):
    return Flag(kind, group, page, "field", evidence, reason, clause)


def test_sections_follow_urgency_and_skip_empty_ones():
    flags = [
        _flag(FlagKind.UNREADABLE, Group.CANNOT_READ),
        _flag(FlagKind.MISSING_STAMP, Group.ASK_HOSPITAL, page="p2"),
        _flag(FlagKind.PED_PHRASE, Group.INFO),
    ]
    html = render_report(flags, POLICY, PAGES)
    ask = html.index("Ask the hospital before you leave")
    look = html.index("Please look at the paper yourself")
    info = html.index("For your information")
    assert ask < look < info
    assert "Check before you file the claim" not in html
    assert "1 to ask the hospital" in html and "1 we could not read" in html


def test_model_text_is_escaped():
    html = render_report(
        [_flag(FlagKind.PED_PHRASE, Group.ASK_HOSPITAL, evidence="<script>alert(1)</script>")],
        POLICY,
        PAGES,
    )
    assert "<script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_card_shows_page_label_and_policy_clause():
    html = render_report(
        [_flag(FlagKind.PED_PHRASE, Group.ASK_HOSPITAL, clause="Excl01")], POLICY, PAGES
    )
    assert "Discharge summary, page 1" in html
    assert "Excl01" in html and "Pre-existing diseases" in html
    assert "36 months of continuous cover" in html


def test_bill_page_label_uses_its_position():
    html = render_report(
        [_flag(FlagKind.MISSING_STAMP, Group.ASK_HOSPITAL, page="p2")], POLICY, PAGES
    )
    assert "Bill, page 2" in html


def test_no_flags_says_so_without_promising_payment():
    html = render_report([], POLICY, PAGES)
    assert "nothing to ask about" in html
    assert "not a promise that the claim will be paid" in html


def test_footer_carries_accuracy_note_and_limits():
    html = render_report([], POLICY, PAGES)
    assert ACCURACY_NOTE in html
    assert "not legal or medical advice" in html
    assert "does not send your papers to the insurer or the hospital" in html


def test_cli_writes_a_report_from_recordings(tmp_path: Path):
    packs = tmp_path / "packs"
    generate(packs, n=2, seed=4)
    store = RecordingStore(tmp_path / "rec.jsonl")
    _write_oracle_recordings(packs, store)
    pack = sorted(p for p in packs.iterdir() if p.is_dir())[0]
    out = tmp_path / "report.html"

    assert main(["--pack", str(pack), "--recordings", str(store.path), "--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>")
    assert POLICY.product in html or "Sample" in html


def test_bare_yes_no_evidence_is_not_shown_as_paper_text():
    flag = _flag(FlagKind.MISSING_SIGNATURE, Group.ASK_HOSPITAL, evidence="no")
    html = render_report([flag], POLICY, PAGES)
    assert "On the paper" not in html


def test_clause_without_a_page_points_to_the_wording(tmp_path):
    from daava_darpan.policy import load_policy

    path = tmp_path / "mine.yaml"
    path.write_text("insurer: Mine\nstart_date: 01/04/2023\nped_waiting_months: 36\n", "utf-8")
    policy = load_policy(path)
    flag = Flag(
        FlagKind.INVESTIGATION_ONLY,
        Group.ASK_HOSPITAL,
        "p1",
        "bill_lines",
        "",
        "Tests only.",
        clause_id="Excl04",
    )
    html = render_report([flag], policy, [PageRef("p1", DocKind.BILL, "b.jpg")])
    assert "Excl04, in your policy wording" in html
    assert "page None" not in html
