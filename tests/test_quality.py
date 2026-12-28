from __future__ import annotations

from pathlib import Path

from daava_darpan.policy import POLICY_DIR, load_policy
from daava_darpan.quality import check_retake, main, needs_retake, receipt_needs_retake, tally
from daava_darpan.schema import FIELDS, DocKind, FlagKind, Group, PageReading, Status, Value

POLICY = load_policy(POLICY_DIR / "SAMPLE-HEALTH-001.yaml")
ROOT = Path(__file__).resolve().parents[1]


def _page(accepted: int) -> PageReading:
    names = FIELDS[DocKind.BILL]
    fields = {
        name: Value(
            text="x", status=Status.ACCEPT if i < accepted else Status.ABSTAIN, page_id="p1"
        )
        for i, name in enumerate(names)
    }
    return PageReading(page_id="p1", kind=DocKind.BILL, fields=fields)


def test_a_page_mostly_unread_asks_for_a_retake() -> None:
    n = len(FIELDS[DocKind.BILL])
    assert needs_retake(_page(0))
    assert not needs_retake(_page(1))
    flags = check_retake([_page(0)], POLICY)
    assert [(f.kind, f.group, f.page_id) for f in flags] == [
        (FlagKind.RETAKE_PHOTO, Group.CANNOT_READ, "p1")
    ]
    assert "Retake" in flags[0].reason
    assert check_retake([_page(n)], POLICY) == []


def test_receipt_rule_and_tally_on_recorded_rows() -> None:
    def row(blur: str, date: str | None, total: str | None) -> dict:
        return {"condition": {"blur": blur}, "read": {"two reads": {"date": date, "total": total}}}

    assert receipt_needs_retake(row("Mb2", None, None))
    assert not receipt_needs_retake(row("Mb2", "01/01/2015", None))
    rows = [
        row("none", "1", "2"),
        row("Mb2", None, None),
        row("Ob820", "1", None),
        row("scan", "1", "2"),
    ]
    assert tally(rows) == {
        "sharp photos": {"photos": 1, "retake": 0},
        "blurred photos": {"photos": 2, "retake": 1},
        "scans": {"photos": 1, "retake": 0},
    }


def test_recorded_smartdoc_run_gives_the_published_counts(capsys) -> None:
    results = ROOT / "runs/heldout-nf4/results/as-run/smartdoc/receipts.jsonl"
    assert main(["--results", str(results)]) == 0
    out = capsys.readouterr().out
    assert "| 300 blurred photos | 148 |" in out
    assert "| 160 sharp photos | 10 |" in out
    assert "| 10 scans | 0 |" in out
