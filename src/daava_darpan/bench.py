"""Public receipt benchmark: the date and total read off scanned receipts, against Tesseract.

Two public test sets, fetched at pinned revisions from the Hugging Face Hub:

- SROIE (ICDAR 2019 scanned receipts, Malaysia): 347 receipts, date and total.
- CORD-v2 (receipts, Indonesia, CC BY 4.0): 100 receipts, total only (CORD labels no date).

Patram reads each receipt with the same two bill prompts the claim checker sends, so the answers
are what the product would see. Each answer is reduced to the receipt's date and total, then:

- "two reads" accepts a value only when both reads give the same one, as the claim checker does;
- "read A" and "read B" take one read at its word;
- "Tesseract" runs plain OCR and picks the date and the largest amount on a TOTAL line.

Totals are compared as numbers in the receipt's own currency ("RM 9.00" equals "9"; in CORD,
"60.000" is sixty thousand rupiah). The claim checker's rupee parser is not used here, so the
scores measure reading, not currency handling.

    python -m daava_darpan.bench fetch --dataset sroie --out bench/sroie
    python -m daava_darpan.bench run --data bench/sroie --recordings rec.jsonl --out results/sroie
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .evaluate import _wilson
from .normalize import normalize_date
from .schema import FIELDS, DocKind

FIELD_NAMES = ("date", "total")
READ_FIELDS = {"date": "bill_date", "total": "total"}  # benchmark field -> claim-checker field


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    split: str
    fields: tuple[str, ...]
    thousands: str  # the receipts' thousands separator
    licence: str


SOURCES: dict[str, Source] = {
    "sroie": Source(
        "podbilabs/sroie-donut",
        "2bf705b1affdaea2066336ff7f46334f70b2f5dc",
        "test",
        ("date", "total"),
        ",",
        "ICDAR 2019 SROIE competition data; no licence stated, used for evaluation only",
    ),
    "cord": Source(
        "naver-clova-ix/cord-v2",
        "7f0115a4b758a71d6473b8d085751692da2fef98",
        "test",
        ("total",),
        ".",
        "CC BY 4.0",
    ),
}

METHODS = ("two reads", "read A", "read B", "Tesseract")


def labels_from(dataset: str, ground_truth: str) -> dict[str, str]:
    """The fields a test set labels, from its ground-truth JSON; an empty label is left out."""
    parse = json.loads(ground_truth)["gt_parse"]
    if dataset == "sroie":
        found = {"date": parse.get("date"), "total": parse.get("total")}
    else:
        total = parse.get("total") or {}
        if isinstance(total, list):
            total = total[0] if total else {}
        found = {"total": total.get("total_price")}
    return {k: v.strip() for k, v in found.items() if isinstance(v, str) and v.strip()}


_MONEY_RE = re.compile(r"\d[\d.,]*")


def money(text: str | None, thousands: str) -> Decimal | None:
    """The amount in text as a number, or None. `thousands` is the receipt's separator."""
    if not text:
        return None
    found = _MONEY_RE.findall(text.replace(" ", ""))
    if len(found) != 1:
        return None  # no amount, or several: not one total
    token = found[0].strip(".,")
    if thousands == ".":
        token = token.replace(".", "").replace(",", "")
    else:
        token = token.replace(",", "")
    try:
        return Decimal(token)
    except InvalidOperation:
        return None


def field_key(field: str, text: str | None, thousands: str) -> str | None:
    """A comparable form of a date or total: DD/MM/YYYY, or the amount as a plain number."""
    if not text:
        return None
    if field == "date":
        return normalize_date(text)
    amount = money(text, thousands)
    return None if amount is None else format(amount.normalize(), "f")


# --- Tesseract baseline --------------------------------------------------------------------

_DATE_RES = (
    re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b"),
    re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b"),
    re.compile(r"\b\d{1,2}\s*[A-Za-z]{3,9}\s*\d{2,4}\b"),
)
_TOTAL_LINE_RE = re.compile(r"total|amount\s*due|nett|jumlah", re.IGNORECASE)
_NOT_TOTAL_RE = re.compile(r"sub|qty|quantity|items?\b|disc|tax|gst|change|tunai|cash", re.I)
_AMOUNT_RE = re.compile(r"\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?")


def tesseract_fields(text: str, thousands: str) -> dict[str, str | None]:
    """The first date in the OCR text, and the largest amount on a TOTAL line."""
    date = None
    for pattern in _DATE_RES:
        for match in pattern.finditer(text):
            if normalize_date(match.group()):
                date = match.group()
                break
        if date:
            break
    best: tuple[Decimal, str] | None = None
    for line in text.splitlines():
        if not _TOTAL_LINE_RE.search(line) or _NOT_TOTAL_RE.search(line):
            continue
        for token in _AMOUNT_RE.findall(line):
            amount = money(token, thousands)
            if amount is not None and (best is None or amount > best[0]):
                best = (amount, token)
    return {"date": date, "total": best[1] if best else None}


# --- Data ----------------------------------------------------------------------------------


def fetch(dataset: str, out: Path) -> int:
    """Write a test set's images as stored, with labels.jsonl; returns the receipt count."""
    from datasets import Image, load_dataset  # optional: only the benchmark needs it

    source = SOURCES[dataset]
    rows = load_dataset(source.repo, split=source.split, revision=source.revision)
    rows = rows.cast_column("image", Image(decode=False))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "labels.jsonl", "w", encoding="utf-8") as fh:
        for i, row in enumerate(rows):
            # Parquet sets keep the bytes; image-folder sets give the cached file's path instead.
            data = row["image"]["bytes"] or Path(row["image"]["path"]).read_bytes()
            ext = ".png" if data[:4] == b"\x89PNG" else ".jpg"
            name = f"{dataset}_{i:04d}{ext}"
            (out / name).write_bytes(data)
            record = {"id": name, "image": name, "dataset": dataset}
            record |= labels_from(dataset, row["ground_truth"])
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(rows)


def load_labels(data: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in (data / "labels.jsonl").read_text().splitlines() if line]


# --- Reading -------------------------------------------------------------------------------


def patram_reads(backend: Any, image: Path) -> dict[str, dict[str, str | None]]:
    """Read A and read B of a receipt with the claim checker's bill prompts, as raw strings."""
    from .reader.gate import _parse_json_fields, _parse_lines_read
    from .reader.prompts import prompts_for

    spec_a, spec_b = prompts_for(DocKind.BILL)
    expected = FIELDS[DocKind.BILL]
    fields_a = _parse_json_fields(backend.generate(image, spec_a.prompt_id, spec_a.text), expected)[
        0
    ]
    fields_b = _parse_lines_read(backend.generate(image, spec_b.prompt_id, spec_b.text), expected)[
        0
    ]
    return {
        "read A": {f: fields_a.get(READ_FIELDS[f]) for f in FIELD_NAMES},
        "read B": {f: fields_b.get(READ_FIELDS[f]) for f in FIELD_NAMES},
    }


def gate(field: str, raw_a: str | None, raw_b: str | None, thousands: str) -> str | None:
    """Accept a value only when both reads reduce to the same one."""
    key_a, key_b = field_key(field, raw_a, thousands), field_key(field, raw_b, thousands)
    return raw_a if key_a is not None and key_a == key_b else None


class TesseractCache:
    """OCR text per image, keyed by image bytes, so a run replays without Tesseract installed."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._rows: dict[str, dict[str, Any]] = {}
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line:
                    row = json.loads(line)
                    self._rows[row["image_sha256"]] = row

    def text(self, image: Path, live: bool) -> tuple[str, float | None]:
        digest = hashlib.sha256(Path(image).read_bytes()).hexdigest()
        if digest not in self._rows:
            if not live:
                raise KeyError(f"no Tesseract text for {image}; run with --live")
            import pytesseract  # optional: only a live benchmark run needs it
            from PIL import Image

            start = time.perf_counter()
            with Image.open(image) as img:
                text = pytesseract.image_to_string(img)
            row = {"image_sha256": digest, "text": text, "seconds": time.perf_counter() - start}
            self._rows[digest] = row
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        row = self._rows[digest]
        return row["text"], row.get("seconds")


# --- Scoring -------------------------------------------------------------------------------


def _rate(k: int, n: int) -> dict[str, Any]:
    if n == 0:
        return {"value": None, "k": 0, "n": 0, "ci": None}
    low, high = _wilson(k, n)
    return {"value": k / n, "k": k, "n": n, "ci": [round(low, 4), round(high, 4)]}


def score(rows: list[dict[str, Any]], thousands: dict[str, str]) -> dict[str, Any]:
    """Per method and field: share of receipts read right, and accuracy among values given."""
    out: dict[str, Any] = {}
    for method in METHODS:
        per_field = {}
        for field in FIELD_NAMES:
            right = given = n = 0
            for row in rows:
                truth = row["truth"].get(field)
                if truth is None or method not in row["read"]:
                    continue
                sep = thousands[row["dataset"]]
                n += 1
                value = field_key(field, row["read"][method].get(field), sep)
                if value is not None:
                    given += 1
                    right += value == field_key(field, truth, sep)
            if n:
                per_field[field] = {
                    "accuracy": _rate(right, n),
                    "given": _rate(given, n),
                    "accuracy_when_given": _rate(right, given),
                }
        if per_field:
            out[method] = per_field
    return out


def _fmt(rate: dict[str, Any] | None) -> str:
    if not rate or rate["value"] is None:
        return "-"
    low, high = rate["ci"]
    return f"{rate['k']} of {rate['n']} ({rate['value']:.1%}; {low:.1%} to {high:.1%})"


def format_markdown(metrics: dict[str, Any]) -> str:
    lines = [f"## {metrics['label']}", ""]
    for field in FIELD_NAMES:
        if not any(field in by for by in metrics["scores"].values()):
            continue
        lines += [
            f"### {field.capitalize()}",
            "",
            "| Method | Read right | Value given | Right when given |",
            "| --- | --- | --- | --- |",
        ]
        for method, by in metrics["scores"].items():
            if field in by:
                s = by[field]
                lines.append(
                    f"| {method} | {_fmt(s['accuracy'])} | {_fmt(s['given'])} "
                    f"| {_fmt(s['accuracy_when_given'])} |"
                )
        lines.append("")
    speed = metrics.get("seconds_per_receipt") or {}
    if speed:
        lines += ["| Seconds per receipt | Mean |", "| --- | --- |"]
        lines += [f"| {method} | {value} |" for method, value in speed.items()]
        lines.append("")
    return "\n".join(lines)


# --- Run -----------------------------------------------------------------------------------


def run(
    data_dirs: list[Path],
    backend: Any | None,
    tesseract: TesseractCache | None,
    live: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read every receipt with each available method; return per-receipt rows and timings."""
    rows: list[dict[str, Any]] = []
    tess_seconds: list[float] = []
    for data in data_dirs:
        for label in load_labels(data):
            sep = SOURCES[label["dataset"]].thousands
            image = data / label["image"]
            read: dict[str, dict[str, str | None]] = {}
            if backend is not None:
                read |= patram_reads(backend, image)
                read["two reads"] = {
                    f: gate(f, read["read A"][f], read["read B"][f], sep) for f in FIELD_NAMES
                }
            if tesseract is not None:
                text, seconds = tesseract.text(image, live)
                read["Tesseract"] = tesseract_fields(text, sep)
                if seconds is not None:
                    tess_seconds.append(seconds)
            truth = {f: label[f] for f in SOURCES[label["dataset"]].fields if f in label}
            rows.append(
                {"id": label["id"], "dataset": label["dataset"], "truth": truth, "read": read}
            )
    speed: dict[str, Any] = {}
    if tess_seconds:
        speed["Tesseract"] = round(sum(tess_seconds) / len(tess_seconds), 2)
    return rows, speed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m daava_darpan.bench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="download a test set at its pinned revision")
    f.add_argument("--dataset", choices=sorted(SOURCES), required=True)
    f.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run", help="read and score receipts")
    r.add_argument("--data", type=Path, action="append", required=True, help="repeatable")
    r.add_argument("--recordings", type=Path, help="Patram answers (replayed, or recorded live)")
    r.add_argument("--tesseract-text", type=Path, help="Tesseract text cache")
    r.add_argument("--live", action="store_true", help="call Patram and Tesseract for misses")
    r.add_argument("--quant", default="nf4")
    r.add_argument("--label", default="Receipt benchmark")
    r.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "fetch":
        count = fetch(args.dataset, args.out)
        print(f"{args.dataset}: {count} receipts in {args.out}")
        return 0

    backend = store = None
    if args.recordings is not None:
        from .reader import RecordingBackend, RecordingStore, ReplayBackend

        store = RecordingStore(args.recordings, tag=f"patram-{args.quant}")
        if args.live:
            from .reader import PatramBackend

            backend = RecordingBackend(PatramBackend(quant=args.quant), store)
        else:
            backend = ReplayBackend(store)
    tesseract = TesseractCache(args.tesseract_text) if args.tesseract_text else None
    if backend is None and tesseract is None:
        print("Give --recordings, --tesseract-text or both.", file=sys.stderr)
        return 1
    try:
        rows, speed = run(args.data, backend, tesseract, args.live)
    except KeyError as exc:
        print(exc, file=sys.stderr)
        return 1
    if store is not None:
        per_image = _seconds_per_image(store, args.data)
        if per_image:
            speed["two reads"] = round(sum(per_image.values()) / len(per_image), 2)
    metrics = {
        "label": args.label,
        "datasets": {
            name: {"repo": s.repo, "revision": s.revision, "split": s.split, "licence": s.licence}
            for name, s in SOURCES.items()
            if any(row["dataset"] == name for row in rows)
        },
        "receipts": len(rows),
        "scores": score(rows, {name: s.thousands for name, s in SOURCES.items()}),
        "seconds_per_receipt": speed,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with open(args.out / "receipts.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    table = format_markdown(metrics)
    (args.out / "metrics.md").write_text(table, encoding="utf-8")
    print(table)
    return 0


def _seconds_per_image(store: Any, data_dirs: list[Path]) -> dict[str, float]:
    """Seconds Patram spent on each receipt, summed over its recorded calls."""
    totals: dict[str, float] = {}
    for row in (json.loads(x) for x in store.path.read_text().splitlines() if x):
        if row.get("seconds") is not None:
            totals[row["image_sha256"]] = totals.get(row["image_sha256"], 0.0) + row["seconds"]
    wanted = {
        hashlib.sha256((d / lab["image"]).read_bytes()).hexdigest()
        for d in data_dirs
        for lab in load_labels(d)
    }
    return {k: v for k, v in totals.items() if k in wanted}


if __name__ == "__main__":
    raise SystemExit(main())
