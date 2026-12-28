"""Build the "Real documents" page data: public receipts and phone photos with Patram's reads.

    python -m daava_darpan.web.real --cord bench/cord --smartdoc bench/smartdoc

Picks a few examples of each outcome from recorded runs, so a visitor sees Patram 1.5 read
documents nobody here made: both reads agree and are right, the reads disagree and a person
checks, both reads agree on the same mistake, and a blurred photo with nothing read, which the
report sends back for a retake.
Images are CORD (CC BY 4.0) and SmartDoc-QA (CC BY 4.0), resized for the web.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps

from ..bench import SOURCES, field_key
from ..quality import receipt_needs_retake

ROOT = Path(__file__).resolve().parents[3]
STATIC_REAL = Path(__file__).resolve().parent / "static" / "real"
RECEIPTS = ROOT / "runs/receipts-nf4/results/receipts/receipts.jsonl"
PHOTOS = ROOT / "runs/heldout-nf4/results/as-run/smartdoc/receipts.jsonl"
CREDIT = {
    "cord": "CORD v2 (Park et al., 2019), CC BY 4.0",
    "smartdoc": "SmartDoc-QA (Nayef et al., 2015), CC BY 4.0",
}


def _key(row: dict, read: str) -> str | None:
    sep = SOURCES[row["dataset"]].thousands
    return field_key("total", row["read"].get(read, {}).get("total"), sep)


def outcome(row: dict) -> str:
    """agree_right, agree_wrong, disagree (sent to a person), or none (nothing read)."""
    truth = field_key("total", row["truth"].get("total"), SOURCES[row["dataset"]].thousands)
    a, b, kept = _key(row, "read A"), _key(row, "read B"), _key(row, "two reads")
    if kept is not None:
        return "agree_right" if kept == truth else "agree_wrong"
    return "disagree" if a is not None or b is not None else "none"


def pick(rows: list[dict], want: dict[str, int]) -> list[dict]:
    """The first rows (in file order) of each wanted outcome."""
    chosen: list[dict] = []
    for name, count in want.items():
        chosen += [r for r in rows if outcome(r) == name][:count]
    return chosen


def _entry(row: dict, image: Path, out: Path, retake: bool | None = None) -> dict:
    name = f"{row['dataset']}_{Path(row['id']).stem}.jpg"
    with Image.open(image) as img:
        small = ImageOps.exif_transpose(img).convert("RGB")
        small.thumbnail((720, 960))
        small.save(out / name, quality=82)
    return {
        "id": row["id"],
        "dataset": row["dataset"],
        "image": f"/static/real/{name}",
        "credit": CREDIT[row["dataset"]],
        "condition": (row.get("condition") or {}).get("blur"),
        "truth": row["truth"].get("total"),
        "read_a": row["read"].get("read A", {}).get("total"),
        "read_b": row["read"].get("read B", {}).get("total"),
        "kept": row["read"].get("two reads", {}).get("total"),
        "tesseract": row["read"].get("Tesseract", {}).get("total"),
        "outcome": outcome(row),
        "retake": retake,
    }


def build(cord: Path, smartdoc: Path | None, out: Path = STATIC_REAL) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    receipts = [json.loads(x) for x in RECEIPTS.read_text().splitlines() if x.strip()]
    cord_rows = [r for r in receipts if r["dataset"] == "cord" and r["truth"].get("total")]
    items = [
        _entry(r, cord / r["id"], out)
        for r in pick(cord_rows, {"agree_right": 3, "disagree": 1, "agree_wrong": 1})
    ]
    if smartdoc is not None:
        photos = [json.loads(x) for x in PHOTOS.read_text().splitlines() if x.strip()]
        photos = [r for r in photos if (smartdoc / r["id"]).is_file()]
        sharp = [r for r in photos if r["condition"]["blur"] == "none"]
        blurred = [r for r in photos if r["condition"]["blur"] not in ("none", "scan")]
        for row in pick(sharp, {"agree_right": 2, "disagree": 1}):
            items.append(_entry(row, smartdoc / row["id"], out, retake=False))
        retakes = [r for r in blurred if receipt_needs_retake(r)][:1]
        shared = [r for r in blurred if outcome(r) == "agree_wrong"][:1]
        for row in retakes + shared:
            items.append(_entry(row, smartdoc / row["id"], out, retake=receipt_needs_retake(row)))
    data = {"items": items}
    (out / "real.json").write_text(json.dumps(data, indent=1))
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m daava_darpan.web.real", description=__doc__)
    ap.add_argument("--cord", type=Path, required=True)
    ap.add_argument("--smartdoc", type=Path)
    args = ap.parse_args(argv)
    data = build(args.cord, args.smartdoc)
    print(f"wrote {len(data['items'])} examples to {STATIC_REAL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
