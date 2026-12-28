"""Public receipt benchmark: the date and total read off scanned receipts, against Tesseract.

Two public test sets, fetched at pinned revisions from the Hugging Face Hub:

- SROIE (ICDAR 2019 scanned receipts, Malaysia): 347 receipts, date and total.
- CORD-v2 (receipts, Indonesia, CC BY 4.0): 100 receipts, total only (CORD labels no date).
- SmartDoc-QA (Zenodo, CC BY 4.0): 10 French receipts photographed with two smartphones under
  set light levels, motion blur and defocus. Only the selected photos are pulled out of the
  13.7 GB archive, by HTTP range requests; scores are also broken down by blur.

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
import http.client
import io
import json
import re
import sys
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .evaluate import _wilson
from .normalize import normalize_date
from .schema import FIELDS, DocKind
from .speed import format_model_facts, model_facts

# Downloads name the client: some servers refuse Python's default user agent.
USER_AGENT = "daava-darpan (+https://github.com/Sreejesh06/daava-darpan)"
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
    "smartdoc": Source(
        "zenodo.org/records/5293201",
        "v1.0, md5 643c5e54606626694b17ac5b8984baab",
        "receipts 21 to 30",
        ("date", "total"),
        "",  # French receipts print both 21.28 and 26,73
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
    if thousands == "":
        # Either convention: a separator before the last two digits is the decimal point.
        cents = re.fullmatch(r"(.*?)[.,](\d{2})", token)
        whole = (cents.group(1) if cents else token).replace(".", "").replace(",", "")
        token = f"{whole}.{cents.group(2)}" if cents else whole
    elif thousands == ".":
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
    if dataset == "smartdoc":
        return fetch_smartdoc(open_remote_zip(SMARTDOC_URL), out)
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


# --- SmartDoc-QA ---------------------------------------------------------------------------

SMARTDOC_URL = "https://zenodo.org/records/5293201/files/Dataset%20SmartDoc-QA.zip?download=1"
# Date and amount paid on receipts 21 to 30, read by hand from each Ground_truth/page_N.txt and
# checked against the receipt's original scan.
SMARTDOC_RECEIPTS: dict[int, tuple[str, str]] = {
    21: ("02/05/2015", "21.28"),
    22: ("25/04/2015", "1.15"),
    23: ("25/04/2015", "4.72"),
    24: ("01/05/2015", "2.50"),
    25: ("01/05/2015", "2.50"),
    26: ("02/05/2015", "26.73"),
    27: ("02/05/2015", "23.65"),
    28: ("30/04/2015", "5.15"),
    29: ("04/05/2015", "4.84"),
    30: ("28/04/2015", "9.41"),
}
# Mb = motion blur, Ob = defocus. The Samsung numbers its defocus 1 to 4; the Nokia by focus
# setting (820 to 940). The two scales are not the same, so they are reported apart.
BLUR_ORDER = (
    "scan",
    "none",
    "Mb1",
    "Mb2",
    "Ob1",
    "Ob2",
    "Ob3",
    "Ob4",
    "Ob820",
    "Ob830",
    "Ob840",
    "Ob940",
)
_COMMON_BLUR = ("Mb2", "Ob1", "Ob2", "Ob820", "Ob940")  # taken at every light and angle
_SMARTDOC_PHOTO = re.compile(
    r"Captured_Images/(Samsung|Nokia)_phone/Images/([MS])_Img_[A-Za-z]+_D(\d+)_L(\d)_r\d+_"
    r"(a-?\d+_b-?\d+)(?:_(Mb\d|Ob\d+))?\.jpg$"
)
_SMARTDOC_SCAN = re.compile(r"Original_documents/page_(\d+)\.jpg$")


def smartdoc_condition(name: str) -> dict[str, Any] | None:
    """Receipt number and capture conditions from an archive path; None if not a receipt."""
    photo, scan = _SMARTDOC_PHOTO.search(name), _SMARTDOC_SCAN.search(name)
    if photo:
        phone, series, doc, light, angle, blur = photo.groups()
        cond = {
            "doc": int(doc),
            "phone": phone.lower(),
            "series": series,  # M: the multi-condition set; S: one condition changed at a time
            "light": int(light),
            "angle": angle,
            "blur": blur or "none",
        }
    elif scan:
        cond = {
            "doc": int(scan.group(1)),
            "phone": "scan",
            "series": None,
            "light": None,
            "angle": None,
            "blur": "scan",
        }
    else:
        return None
    return cond if cond["doc"] in SMARTDOC_RECEIPTS else None


def smartdoc_selected(cond: dict[str, Any] | None) -> bool:
    """The grid read: scans; straight-on photos with no blur at every light, the common blurs
    at lights 2 to 4, and every blur level at light 2."""
    if cond is None:
        return False
    if cond["blur"] == "scan":
        return True
    if cond["angle"] != "a0_b0":
        return False
    if cond["blur"] == "none":
        return True
    return cond["light"] == 2 or (cond["light"] in (3, 4) and cond["blur"] in _COMMON_BLUR)


def _smartdoc_name(cond: dict[str, Any]) -> str:
    if cond["blur"] == "scan":
        return f"smartdoc_D{cond['doc']}_scan.jpg"
    tail = "" if cond["blur"] == "none" else f"_{cond['blur']}"
    where = f"{cond['phone']}_{cond['series']}_L{cond['light']}_{cond['angle']}"
    return f"smartdoc_D{cond['doc']}_{where}{tail}.jpg"


def fetch_smartdoc(archive: zipfile.ZipFile | RemoteZip, out: Path, workers: int = 4) -> int:
    """Write the selected receipt photos of a SmartDoc-QA archive, with labels.jsonl.

    A RemoteZip is read `workers` members at a time; a local ZipFile, one at a time."""
    picks: dict[str, tuple[str, dict[str, Any]]] = {}
    for member in archive.namelist():
        cond = smartdoc_condition(member)
        if smartdoc_selected(cond):
            picks.setdefault(_smartdoc_name(cond), (member, cond))  # a few members repeat
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(picks)

    def save(name: str) -> None:
        (out / name).write_bytes(archive.read(picks[name][0]))

    if isinstance(archive, RemoteZip):
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(save, names))  # list() re-raises the first failure
    else:
        for name in names:
            save(name)
    with open(out / "labels.jsonl", "w", encoding="utf-8") as fh:
        for name in names:
            cond = picks[name][1]
            date, total = SMARTDOC_RECEIPTS[cond["doc"]]
            record = {
                "id": name,
                "image": name,
                "dataset": "smartdoc",
                "date": date,
                "total": total,
                "condition": cond,
            }
            fh.write(json.dumps(record) + "\n")
    return len(picks)


class _HttpRange(io.RawIOBase):
    """A remote file read by HTTP range requests; zipfile uses it to read the central directory."""

    def __init__(self, url: str) -> None:
        # The URL is kept as given: where it redirects to can be a link that expires.
        self.url, self.pos = url, 0
        with urllib.request.urlopen(
            urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT}),
            timeout=60,
        ) as r:
            self.size = int(r.headers["Content-Length"])

    def get(self, start: int, end: int, tries: int = 4) -> bytes:
        """Bytes start..end inclusive, retried when the server drops or shortens a response."""
        end = min(end, self.size - 1)
        headers = {"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT}
        request = urllib.request.Request(self.url, headers=headers)
        for attempt in range(tries):
            try:
                with urllib.request.urlopen(request, timeout=300) as r:
                    data = r.read()
                if len(data) == end - start + 1:
                    return data
                problem: object = f"{len(data)} bytes of {end - start + 1}"
            except (OSError, http.client.HTTPException) as exc:  # URLError is an OSError
                problem = exc
            time.sleep(2**attempt)
        raise OSError(f"range {start}-{end} of {self.url} failed {tries} times: {problem}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer: Any) -> int:
        if self.pos >= self.size or not len(buffer):
            return 0
        data = self.get(self.pos, min(self.pos + len(buffer), self.size) - 1)
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


_LOCAL_HEADER = 30  # fixed part of a zip local file header
_LOCAL_EXTRA_ROOM = 1024  # local extra fields are short; read this much past the name


class RemoteZip:
    """Members of a remote zip, each read with one range request and checked by CRC.

    `get(start, end)` returns bytes start..end inclusive. zipfile alone would read a member in
    many small requests; here the central directory gives each member's offset and size.
    """

    def __init__(self, infos: list[zipfile.ZipInfo], get: Any) -> None:
        self._infos = {i.filename: i for i in infos}
        self._get = get

    def namelist(self) -> list[str]:
        return list(self._infos)

    def read(self, name: str) -> bytes:
        info = self._infos[name]
        start = info.header_offset
        want = _LOCAL_HEADER + len(info.orig_filename.encode()) + _LOCAL_EXTRA_ROOM
        blob = self._get(start, start + want + info.compress_size - 1)
        name_len = int.from_bytes(blob[26:28], "little")
        extra_len = int.from_bytes(blob[28:30], "little")
        begin = _LOCAL_HEADER + name_len + extra_len
        if len(blob) < begin + info.compress_size:  # an unusually long local extra field
            blob += self._get(start + len(blob), start + begin + info.compress_size - 1)
        data = blob[begin : begin + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        elif info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{name}: compression method {info.compress_type} is not supported")
        if zlib.crc32(data) != info.CRC:
            raise ValueError(f"{name}: CRC check failed; the download is corrupt")
        return data


def open_remote_zip(url: str) -> RemoteZip:
    """The remote zip's members, after reading only its central directory."""
    remote = _HttpRange(url)
    with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 20)) as archive:
        return RemoteZip(archive.infolist(), remote.get)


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


def agreement_signal(rows: list[dict[str, Any]], thousands: dict[str, str]) -> dict[str, Any]:
    """How often values are right when the two reads agree, and each read when they disagree.

    Only receipts where both reads gave a value count; a missing value is abstention, not a vote.
    """
    out: dict[str, Any] = {}
    for field in FIELD_NAMES:
        agree = [0, 0]
        dis_a = [0, 0]
        dis_b = [0, 0]
        for row in rows:
            truth = row["truth"].get(field)
            reads = row["read"]
            if truth is None or "read A" not in reads or "read B" not in reads:
                continue
            sep = thousands[row["dataset"]]
            want = field_key(field, truth, sep)
            a = field_key(field, reads["read A"].get(field), sep)
            b = field_key(field, reads["read B"].get(field), sep)
            if a is None or b is None:
                continue
            if a == b:
                agree[0] += a == want
                agree[1] += 1
            else:
                dis_a[0] += a == want
                dis_b[0] += b == want
                dis_a[1] += 1
                dis_b[1] += 1
        if agree[1] or dis_a[1]:
            out[field] = {
                "agree": _rate(*agree),
                "disagree_read_a": _rate(*dis_a),
                "disagree_read_b": _rate(*dis_b),
            }
    return out


def format_agreement(signal: dict[str, Any]) -> str:
    """Markdown table for agreement_signal."""

    def cell(rate: dict[str, Any]) -> str:
        if not rate["n"]:
            return "n/a"
        return f"{rate['k']} of {rate['n']} ({100 * rate['value']:.1f}%)"

    lines = [
        "| Field | Right when both reads agree | Disagree: read A right | Disagree: read B right |",
        "| --- | --- | --- | --- |",
    ]
    for field, s in signal.items():
        row = (cell(s["agree"]), cell(s["disagree_read_a"]), cell(s["disagree_read_b"]))
        lines.append(f"| {field} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def score_by_blur(rows: list[dict[str, Any]], thousands: dict[str, str]) -> dict[str, Any]:
    """score() for each blur level of the photographed receipts, in BLUR_ORDER."""
    levels = {row["condition"]["blur"] for row in rows if row.get("condition")}
    return {
        level: score(
            [r for r in rows if (r.get("condition") or {}).get("blur") == level], thousands
        )
        for level in sorted(levels, key=lambda b: BLUR_ORDER.index(b) if b in BLUR_ORDER else 99)
    }


def _blur_table(by_blur: dict[str, Any], field: str) -> list[str]:
    """Per blur level: read right and wrong-among-given for two reads, read A and Tesseract."""
    methods = ("two reads", "read A", "Tesseract")
    lines = [
        f"### {field.capitalize()} by capture",
        "",
        "| Capture | Photos | " + " | ".join(f"{m}: right / wrong / none" for m in methods) + " |",
        "| --- | --- |" + " --- |" * len(methods),
    ]
    for level, scores in by_blur.items():
        cells, n = [], None
        for method in methods:
            s = (scores.get(method) or {}).get(field)
            if not s:
                cells.append("-")
                continue
            n = s["accuracy"]["n"]
            right, given = s["accuracy"]["k"], s["given"]["k"]
            cells.append(f"{right} / {given - right} / {n - given}")
        lines.append(f"| {level} | {n if n is not None else '-'} | " + " | ".join(cells) + " |")
    return [*lines, ""]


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
    for field in FIELD_NAMES:
        if metrics.get("by_blur"):
            lines += _blur_table(metrics["by_blur"], field)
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
            row = {"id": label["id"], "dataset": label["dataset"], "truth": truth, "read": read}
            if "condition" in label:
                row["condition"] = label["condition"]
            rows.append(row)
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
    g = sub.add_parser("agreement", help="accuracy when the two reads agree or disagree")
    g.add_argument("results", type=Path, nargs="+", help="receipts.jsonl written by run")
    g.add_argument("--blur", help="only photos at this blur level, e.g. none")
    args = parser.parse_args(argv)

    if args.command == "agreement":
        rows = [
            json.loads(line)
            for path in args.results
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        if args.blur is not None:
            rows = [r for r in rows if (r.get("condition") or {}).get("blur") == args.blur]
        print(
            format_agreement(agreement_signal(rows, {n: s.thousands for n, s in SOURCES.items()}))
        )
        return 0

    if args.command == "fetch":
        count = fetch(args.dataset, args.out)
        print(f"{args.dataset}: {count} receipts in {args.out}")
        return 0

    backend = store = patram = None
    if args.recordings is not None:
        from .reader import RecordingBackend, RecordingStore, ReplayBackend

        store = RecordingStore(args.recordings, tag=f"patram-{args.quant}")
        if args.live:
            from .reader import PatramBackend

            patram = PatramBackend(quant=args.quant)
            backend = RecordingBackend(patram, store)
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
        "by_blur": score_by_blur(rows, {name: s.thousands for name, s in SOURCES.items()}),
        "seconds_per_receipt": speed,
    }
    table_extra = ""
    if patram is not None:
        facts = model_facts(
            args.quant, patram.load_seconds, patram.weight_bytes, patram.peak_bytes()
        )
        metrics["model"] = facts
        table_extra = format_model_facts(facts)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with open(args.out / "receipts.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    table = format_markdown(metrics) + table_extra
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
