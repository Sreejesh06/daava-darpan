"""Ask for a retake when nothing on a photo could be read.

A blurred photo mostly comes back as "could not read" from the two-read gate. Rather than hand
the family a page of gaps, the report asks for that page again. The signal is Patram's own
reads, so it needs no separate image model.

    python -m daava_darpan.quality --results runs/heldout-nf4/results/as-run/smartdoc/receipts.jsonl

prints how often the rule asks for a retake on real phone photos, by capture condition.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .schema import FIELDS, Flag, FlagKind, Group, PageReading, Policy, Status

RETAKE_REASON = (
    "Nothing on this page could be read. Retake the photo in good light, flat and in focus,"
    " then check again."
)


def needs_retake(page: PageReading) -> bool:
    """Nothing on the page passed the two-read check: no field, bill item or history line.

    "Nothing", not "most": page 2 of a bill or summary rightly lacks most header fields.
    """
    if any(v.status is Status.ACCEPT for v in page.fields.values()):
        return False
    if any(v.status is Status.ACCEPT for v in page.history_lines):
        return False
    return not any(line.amount.status is Status.ACCEPT for line in page.bill_lines)


def check_retake(readings: list[PageReading], policy: Policy) -> list[Flag]:
    return [
        Flag(
            kind=FlagKind.RETAKE_PHOTO,
            group=Group.CANNOT_READ,
            page_id=page.page_id,
            field="page",
            evidence=f"0 of {len(FIELDS[page.kind])} values read",
            reason=RETAKE_REASON,
        )
        for page in readings
        if needs_retake(page)
    ]


def receipt_needs_retake(row: dict, fields: tuple[str, ...] = ("date", "total")) -> bool:
    """The same rule on a recorded receipt result: fewer than half its fields kept."""
    kept = sum(1 for f in fields if row["read"]["two reads"].get(f) is not None)
    return kept * 2 < len(fields)


def tally(rows: list[dict]) -> dict[str, dict[str, int]]:
    out: dict[str, Counter] = {}
    for row in rows:
        blur = (row.get("condition") or {}).get("blur")
        kind = {"scan": "scans", "none": "sharp photos", None: "scans"}.get(blur, "blurred photos")
        c = out.setdefault(kind, Counter())
        c["photos"] += 1
        c["retake"] += receipt_needs_retake(row)
    return {k: dict(v) for k, v in out.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m daava_darpan.quality", description=__doc__)
    ap.add_argument("--results", type=Path, required=True, help="receipts.jsonl of a recorded run")
    args = ap.parse_args(argv)
    rows = [json.loads(x) for x in args.results.read_text().splitlines() if x.strip()]
    print("| Photos | Asked to retake |\n| --- | --- |")
    for kind, c in sorted(tally(rows).items()):
        print(f"| {c['photos']} {kind} | {c['retake']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
