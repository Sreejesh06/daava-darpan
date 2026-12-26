"""Held-out packs built from documents their publishers put online, with expected outcomes.

Two published PDFs are downloaded, checked against pinned hashes and rendered at 150 dpi with
pypdfium2. Pin its version and every machine gets the same page bytes, so recorded answers replay:

- the "Standard Discharge Card" a TPA publishes for hospitals. synth.forms types ten fictional
  stays onto it (real-format/);
- a filled discharge summary that MediKloud, a hospital software vendor, publishes as a sample:
  a made-up patient, on a layout that no prompt or rule here was written against
  (sample-summary/).

Neither PDF is stored in this repository. The expected values and issues of the sample are
written below, read off the document by hand before any model read it.

    pip install pypdfium2==5.13.0
    python -m daava_darpan.published --out data/published
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .bench import USER_AGENT
from .schema import DocKind, FlagKind, PackManifest, PackTruth, PageRef, PlantedIssue, dump
from .synth import forms

DPI = 150
RENDERER = "pypdfium2==5.13.0"


@dataclass(frozen=True)
class Source:
    url: str
    sha256: str

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


CARD = Source(forms.CARD_SOURCE, "7ef4ee606f0f0864a5fcc9c23e1341bf138fdf0e0af39edcd414c4fbdc854c97")
SAMPLE_SUMMARY = Source(
    "https://www.medikloud.com/downloads/medikloud-discharge-summary-format.pdf",
    "41641479823e40764c52e8e9648b01127154095cbdd8bda81de43f681d6d0d0e",
)
SAMPLE_PDF_PAGES = (4, 5, 6)  # pages 1-3 are the blank form, page 7 an advert
SAMPLE_PACK_ID = "ds01"
SAMPLE_PAGE_IDS = ("p1_discharge_summary", "p2_discharge_summary", "p3_discharge_summary")

# Read off the sample by hand. The diagnosis is left out: the final diagnosis is two conditions
# with ICD codes, so an exact-match score would call a fair paraphrase wrong; it is reported by
# eye instead. No page carries a stamp. The last page has typed "(signed)" lines but no ink
# signature, which a TPA does not accept; pages 1 and 2 are not meant to be signed, so a
# signature flag there counts as a flag nobody needed.
SAMPLE_FIELDS: dict[str, dict[str, str]] = {
    "p1_discharge_summary": {
        "patient_name": "Lakshmi Devi",
        "admission_date": "27/10/2026",
        "discharge_date": "31/10/2026",
        "onset": "2 months",
        "hospital_stamp": "no",
        "doctor_signature": "no",
    },
    "p2_discharge_summary": {"hospital_stamp": "no", "doctor_signature": "no"},
    "p3_discharge_summary": {"hospital_stamp": "no", "doctor_signature": "no"},
}
SAMPLE_HISTORY = {
    "p1_discharge_summary": [
        "Type 2 diabetes for 6 years, on metformin. No past surgery. No known drug allergy."
        " Does not smoke or drink alcohol."
    ],
}
# The built-in sample policy started on 01/04/2024 with a 36-month wait and no declared
# conditions; this stay ends on 31/10/2026, so six years of diabetes is a question to answer.
SAMPLE_ISSUES = (
    PlantedIssue(FlagKind.PED_PHRASE, "p1_discharge_summary", "history_lines"),
    PlantedIssue(FlagKind.MISSING_STAMP, "p1_discharge_summary", "hospital_stamp"),
    PlantedIssue(FlagKind.MISSING_STAMP, "p2_discharge_summary", "hospital_stamp"),
    PlantedIssue(FlagKind.MISSING_STAMP, "p3_discharge_summary", "hospital_stamp"),
    PlantedIssue(FlagKind.MISSING_SIGNATURE, "p3_discharge_summary", "doctor_signature"),
)


def fetch(source: Source, folder: Path) -> Path:
    """The PDF in folder, downloaded first if missing; refuses bytes that differ from the pin."""
    path = folder / source.filename
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(source.url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=120) as response:
            path.write_bytes(response.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != source.sha256:
        raise ValueError(
            f"{path} has sha256 {digest}, not {source.sha256}: the publisher changed the file"
        )
    return path


def pixel_size(points: tuple[float, float], dpi: int) -> tuple[int, int]:
    """Page size in pixels, rounded from its size in points (1/72 inch)."""
    return round(points[0] * dpi / 72), round(points[1] * dpi / 72)


def render_pages(pdf: Path, pages: tuple[int, ...] | list[int], dpi: int = DPI) -> list[Any]:
    """The given 1-based pages as RGB images at dpi."""
    import pypdfium2  # optional: only needed to build these packs

    document = pypdfium2.PdfDocument(str(pdf))
    images = []
    for number in pages:
        page = document[number - 1]
        image = page.render(scale=dpi / 72).to_pil().convert("RGB")
        width, height = pixel_size(page.get_size(), dpi)
        images.append(image.crop((0, 0, width, height)))  # pdfium can round up by a pixel
    return images


def build_sample_summary(pages: list[Any], out_dir: Path) -> PackTruth:
    """Write the sample pack: three discharge-summary pages, pack.json and truth.json."""
    if len(pages) != len(SAMPLE_PAGE_IDS):
        raise ValueError(f"the sample summary has {len(SAMPLE_PAGE_IDS)} pages, got {len(pages)}")
    pack = out_dir / SAMPLE_PACK_ID
    pack.mkdir(parents=True, exist_ok=True)
    refs = []
    for page_id, image in zip(SAMPLE_PAGE_IDS, pages, strict=True):
        image.save(pack / f"{page_id}.png")
        refs.append(PageRef(page_id, DocKind.DISCHARGE_SUMMARY, f"{page_id}.png"))
    dump(PackManifest(SAMPLE_PACK_ID, refs, forms.POLICY_UIN), pack / "pack.json")
    truth = PackTruth(
        pack_id=SAMPLE_PACK_ID,
        condition="render",
        pages={k: dict(v) for k, v in SAMPLE_FIELDS.items()},
        history_lines={k: list(v) for k, v in SAMPLE_HISTORY.items()},
        issues=list(SAMPLE_ISSUES),
    )
    dump(truth, pack / "truth.json")
    return truth


def build(out_dir: Path, pdf_dir: Path) -> dict[str, int]:
    """Download (or reuse) both PDFs, render them and write both pack sets under out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    card_png = pdf_dir / "card.png"
    card_pdf = fetch(CARD, pdf_dir)
    render_pages(card_pdf, (1,))[0].save(card_png)
    cases = forms.build(card_png, out_dir / "real-format")
    sample_pdf = fetch(SAMPLE_SUMMARY, pdf_dir)
    build_sample_summary(render_pages(sample_pdf, SAMPLE_PDF_PAGES), out_dir / "sample-summary")
    sources = [asdict(CARD) | {"renderer": RENDERER, "dpi": DPI}]
    sources.append(asdict(SAMPLE_SUMMARY) | {"renderer": RENDERER, "dpi": DPI})
    (out_dir / "sources.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
    return {"real_format_packs": len(cases), "sample_pages": len(SAMPLE_PAGE_IDS)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m daava_darpan.published", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pdfs", type=Path, help="folder for the downloaded PDFs (default: --out)")
    args = parser.parse_args(argv)
    summary = build(args.out, args.pdfs or args.out)
    print(
        f"real-format packs={summary['real_format_packs']} sample pages={summary['sample_pages']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
