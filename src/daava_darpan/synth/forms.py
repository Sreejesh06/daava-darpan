"""Fictional claim packs on a real, publicly published discharge card, with expected outcomes.

The discharge summary of each case is typed onto the "Standard Discharge Card" that a TPA
publishes for hospitals to use; the bill is drawn in a hospital layout unlike the synthetic
packs', with the shapes real bills have (two pages, discounts, advances, GST). Every patient,
doctor and hospital is fictional, and each case's expected issues are written here before any
model reads it.

The card itself is not redistributed: download it from its publisher and render its page to a
PNG (150 dpi, 1275 x 1650), then pass that file as --card.

    python -m daava_darpan.synth.forms --card card.png --out data/real-format
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw

from ..schema import DocKind, FlagKind, PackManifest, PackTruth, PageRef, PlantedIssue, dump
from .render import _draw_signature, _draw_stamp, _font

CARD_SOURCE = "https://www.paramounttpa.com/Home/images/Download/Standard_Discharge_Card.pdf"
CARD_SIZE = (1275, 1650)
BILL_SIZE = (1240, 1754)
POLICY_UIN = "SAMPLE-HEALTH-001"
HOSPITAL = "Sample City Hospital (fictional)"
FOOTER = "Fictional patient and hospital. Test document, not a medical record."
INK = (20, 22, 26)
MUTED = (96, 100, 108)
RULE = (150, 156, 166)

# Where each value is typed on the card, as (x, y) of the text's top left at 150 dpi.
CARD_SPOTS: dict[str, tuple[int, int]] = {
    "patient_name": (650, 233),
    "mobile": (895, 267),
    "ipd": (395, 301),
    "admission_no": (895, 301),
    "consultant": (650, 336),
    "admission_date": (395, 404),
    "admission_time": (895, 404),
    "discharge_date": (395, 438),
    "discharge_time": (895, 438),
    "provisional_diagnosis": (678, 518),
    "diagnosis": (678, 552),
    "icd": (678, 586),
    "complaints": (678, 652),
    "illness": (678, 718),
    "findings": (678, 755),
    "habits": (678, 822),
    "history": (678, 888),
    "family_history": (678, 922),
    "investigations": (678, 990),
    "course": (678, 1057),
    "advice": (678, 1123),
    "doctor_name": (395, 1185),
    "attendant": (395, 1270),
}
SIGNATURE_AT = (985, 1212)
STAMP_AT = (1060, 1430)


@dataclass
class Bill:
    """One hospital bill; `pages` gives how many items go on each page."""

    total: int
    lines: list[tuple[str, int]]
    rent_per_day: int
    days: int
    stamped: bool = True
    pages: tuple[int, ...] = ()
    gross_label: str | None = None  # printed above deductions when the bill has any


@dataclass
class Case:
    """A fictional stay: the card's values, the bill, and the issues the checks should raise."""

    case_id: str
    patient: str
    admission: str
    discharge: str
    diagnosis: str
    onset: str
    history: list[str]
    bill: Bill
    signed: bool = True
    stamped: bool = True
    bill_discharge: str | None = None  # when the bill disagrees with the summary
    expected: list[tuple[FlagKind, str, str]] = field(default_factory=list)
    note: str = ""


def _room(days: int, rate: int) -> tuple[str, int]:
    return (f"Room charges, semi-private ({days} days x Rs. {rate:,})", days * rate)


CASES: list[Case] = [
    Case(
        "rf01",
        "Kavya Sample",
        "10/08/2026",
        "13/08/2026",
        "Dengue fever with thrombocytopenia",
        "5 days",
        ["No significant past history."],
        Bill(
            30000,
            [
                _room(3, 3500),
                ("Doctor visits", 4500),
                ("Pharmacy and IV fluids", 9800),
                ("Laboratory investigations", 5200),
            ],
            3500,
            3,
        ),
        note="Clean stay: nothing to ask.",
    ),
    Case(
        "rf02",
        "Rohit Placeholder",
        "02/09/2026",
        "05/09/2026",
        "Hypertensive urgency",
        "2 days",
        ["K/C/O Hypertension for 8 years, on Tab. Amlodipine 5 mg."],
        Bill(
            26800,
            [
                _room(3, 3000),
                ("Doctor visits", 4200),
                ("Pharmacy", 7400),
                ("ECG and blood tests", 6200),
            ],
            3000,
            3,
        ),
        expected=[(FlagKind.PED_PHRASE, "p1_discharge_summary", "history_lines")],
        note="Long-standing condition written into the history.",
    ),
    Case(
        "rf03",
        "Meena Testcase",
        "14/09/2026",
        "17/09/2026",
        "Acute gastroenteritis with dehydration",
        "3 days",
        ["No significant past history."],
        Bill(
            21400,
            [
                _room(3, 2800),
                ("Doctor visits", 3600),
                ("IV fluids and pharmacy", 6800),
                ("Stool and blood tests", 2600),
            ],
            2800,
            3,
        ),
        signed=False,
        expected=[(FlagKind.MISSING_SIGNATURE, "p1_discharge_summary", "doctor_signature")],
        note="Doctor's name printed, signature box left blank.",
    ),
    Case(
        "rf04",
        "Arjun Sample",
        "19/09/2026",
        "22/09/2026",
        "Community acquired pneumonia",
        "6 days",
        ["No significant past history."],
        Bill(
            38900,
            [
                _room(3, 4000),
                ("Doctor visits", 5400),
                ("Antibiotics and pharmacy", 13300),
                ("Chest X-ray and blood tests", 8200),
            ],
            4000,
            3,
        ),
        bill_discharge="23/09/2026",
        expected=[(FlagKind.DATE_MISMATCH, "p2_bill", "discharge_date")],
        note="Bill says a different discharge day than the summary.",
    ),
    Case(
        "rf05",
        "Divya Fiction",
        "01/10/2026",
        "05/10/2026",
        "Acute cholecystitis, laparoscopic cholecystectomy",
        "4 days",
        ["No significant past history."],
        Bill(
            96200,
            [
                _room(4, 4500),
                ("Surgeon and anaesthetist fees", 32000),
                ("Operation theatre charges", 18000),
                ("Pharmacy and consumables", 14600),
                ("Doctor visits", 6000),
                ("Ultrasound abdomen", 3600),
                ("Blood tests", 4000),
            ],
            4500,
            4,
            pages=(4, 3),
        ),
        note="Correct bill over two pages, grand total on the second.",
    ),
    Case(
        "rf06",
        "Sanjay Placeholder",
        "08/10/2026",
        "11/10/2026",
        "Urinary tract infection with fever",
        "4 days",
        ["No significant past history."],
        Bill(
            19600,
            [
                _room(3, 3000),
                ("Doctor visits", 3900),
                ("Pharmacy", 6800),
                ("Urine culture and blood tests", 3900),
                ("Less: discount", 1000),
                ("Less: advance paid", 3000),
            ],
            3000,
            3,
            gross_label="Gross amount",
        ),
        note="Correct bill with a discount and an advance taken off.",
    ),
    Case(
        "rf07",
        "Lata Testcase",
        "12/10/2026",
        "15/10/2026",
        "Viral fever with dehydration",
        "3 days",
        ["No significant past history."],
        Bill(
            24500,
            [
                _room(3, 3200),
                ("Doctor visits", 3600),
                ("Pharmacy and IV fluids", 6400),
                ("Blood tests", 3800),
            ],
            3200,
            3,
        ),
        expected=[(FlagKind.BILL_TOTAL_MISMATCH, "p2_bill", "total")],
        note="Items add up to Rs. 23,400, total printed as Rs. 24,500.",
    ),
    Case(
        "rf08",
        "Farhan Sample",
        "18/10/2026",
        "21/10/2026",
        "Acute pancreatitis",
        "2 days",
        ["No significant past history."],
        Bill(
            52300,
            [
                _room(3, 7500),
                ("Doctor visits", 6300),
                ("Pharmacy", 15200),
                ("CT abdomen and blood tests", 8300),
            ],
            7500,
            3,
        ),
        expected=[(FlagKind.ROOM_RENT_OVER_LIMIT, "p2_bill", "room_rent_per_day")],
        note="Room at Rs. 7,500 a day against a Rs. 5,000 limit.",
    ),
    Case(
        "rf09",
        "Neha Fiction",
        "24/10/2026",
        "26/10/2026",
        "Evaluation of headache",
        "10 days",
        ["No significant past history."],
        Bill(
            24700,
            [
                _room(2, 3500),
                ("MRI brain", 9500),
                ("Blood tests", 4200),
                ("Neurology consultation", 4000),
            ],
            3500,
            2,
        ),
        expected=[(FlagKind.INVESTIGATION_ONLY, "p2_bill", "bill_lines")],
        note="Admitted for tests only.",
    ),
    Case(
        "rf10",
        "Vikram Placeholder",
        "28/10/2026",
        "31/10/2026",
        "Cellulitis of left leg",
        "5 days",
        ["No significant past history."],
        Bill(
            27300,
            [
                _room(3, 3500),
                ("Doctor visits", 4200),
                ("IV antibiotics and pharmacy", 8900),
                ("Blood tests", 3700),
            ],
            3500,
            3,
        ),
        stamped=False,
        expected=[(FlagKind.MISSING_STAMP, "p1_discharge_summary", "hospital_stamp")],
        note="Summary not stamped.",
    ),
]


def _text(draw: ImageDraw.ImageDraw, at: tuple[int, int], text: str, size: int = 18) -> None:
    draw.text(at, text, font=_font(size), fill=INK)


def _footer(draw: ImageDraw.ImageDraw, width: int, height: int, case_id: str) -> None:
    draw.text((60, height - 40), f"{FOOTER}  [{case_id}]", font=_font(13), fill=MUTED)


def render_card(card: Image.Image, case: Case, rng: random.Random) -> Image.Image:
    """Type the case onto the discharge card; sign and stamp it as the case says."""
    img = card.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    doctor = "Dr. R. Example, MD (Medicine)"
    values = {
        "patient_name": case.patient,
        "mobile": "90000 00000",
        "ipd": f"IPD-{case.case_id.upper()}",
        "admission_no": f"ADM-{case.case_id.upper()}",
        "consultant": f"{doctor}, General Medicine",
        "admission_date": case.admission,
        "admission_time": "10:30",
        "discharge_date": case.discharge,
        "discharge_time": "12:00",
        "provisional_diagnosis": case.diagnosis,
        "diagnosis": case.diagnosis,
        "icd": "As per final diagnosis",
        "complaints": f"Symptoms for {case.onset} before admission.",
        "illness": "Admitted for evaluation and treatment.",
        "findings": "Vitals recorded; findings as per case sheet.",
        "habits": "None.",
        "history": " ".join(case.history),
        "family_history": "Not significant.",
        "investigations": "As per attached reports.",
        "course": "Improved with treatment; no complications.",
        "advice": "Medicines as prescribed; review in 7 days.",
        "doctor_name": doctor,
        "attendant": f"{case.patient.split()[0]} (self)",
    }
    for key, value in values.items():
        size = 15 if key in ("consultant", "history", "doctor_name") else 18
        _text(draw, CARD_SPOTS[key], value, size)
    if case.signed:
        _draw_signature(draw, SIGNATURE_AT, rng)
    if case.stamped:
        rgba = img.convert("RGBA")
        _draw_stamp(rgba, STAMP_AT, rng)
        img = rgba.convert("RGB")
        draw = ImageDraw.Draw(img)
    _footer(draw, *CARD_SIZE, case.case_id)
    return img


def _split(lines: list, sizes: tuple[int, ...]) -> list[list]:
    if not sizes:
        return [lines]
    out, start = [], 0
    for size in sizes:
        out.append(lines[start : start + size])
        start += size
    return out


def render_bill(case: Case, rng: random.Random) -> list[Image.Image]:
    """Draw the bill, over as many pages as the case gives; header first, totals last."""
    bill = case.bill
    discharge = case.bill_discharge or case.discharge
    chunks = _split(bill.lines, bill.pages)
    images = []
    serial = 1
    for number, chunk in enumerate(chunks, start=1):
        img = Image.new("RGB", BILL_SIZE, (253, 253, 251))
        draw = ImageDraw.Draw(img)
        draw.text((80, 70), HOSPITAL.upper(), font=_font(34), fill=INK)
        draw.text(
            (80, 118), "21 Example Road, Test Nagar  |  Ph 000-0000000", font=_font(16), fill=MUTED
        )
        draw.line([(80, 150), (1160, 150)], fill=INK, width=2)
        title = "FINAL BILL" if len(chunks) == 1 else f"FINAL BILL (page {number} of {len(chunks)})"
        draw.text((80, 170), title, font=_font(24), fill=INK)
        y = 220
        if number == 1:
            head = [
                ("Bill No.", f"SCH/{case.case_id.upper()}/2026"),
                ("Bill Date", discharge),
                ("Patient", case.patient),
                ("Date of Admission", case.admission),
                ("Date of Discharge", discharge),
                ("Room", f"Semi-private, Rs. {bill.rent_per_day:,} per day"),
                ("Room days", str(bill.days)),
            ]
            for label, value in head:
                draw.text((80, y), label, font=_font(17), fill=MUTED)
                draw.text((330, y), value, font=_font(17), fill=INK)
                y += 32
            y += 14
        draw.rectangle([(80, y), (1160, y + 38)], outline=RULE, width=1)
        draw.text((92, y + 9), "Sr.", font=_font(17), fill=INK)
        draw.text((160, y + 9), "Particulars", font=_font(17), fill=INK)
        draw.text((960, y + 9), "Amount (Rs.)", font=_font(17), fill=INK)
        y += 48
        for description, amount in chunk:
            draw.text((92, y), str(serial), font=_font(17), fill=INK)
            draw.text((160, y), description, font=_font(17), fill=INK)
            draw.text((960, y), f"{amount:,}.00", font=_font(17), fill=INK)
            draw.line([(80, y + 30), (1160, y + 30)], fill=(220, 223, 228), width=1)
            y += 40
            serial += 1
        if number < len(chunks):
            draw.text((160, y + 10), "Continued on next page", font=_font(16), fill=MUTED)
        else:
            y += 16
            if bill.gross_label:
                charges = sum(a for d, a in bill.lines if not d.startswith("Less"))
                draw.text((620, y), bill.gross_label, font=_font(18), fill=INK)
                draw.text((960, y), f"{charges:,}.00", font=_font(18), fill=INK)
                y += 36
            draw.line([(600, y), (1160, y)], fill=INK, width=1)
            draw.text((620, y + 10), "Total Amount Payable", font=_font(20), fill=INK)
            draw.text((960, y + 10), f"{bill.total:,}.00", font=_font(20), fill=INK)
            y += 70
            draw.text((80, y + 120), "Billing officer", font=_font(16), fill=MUTED)
            _draw_signature(draw, (90, y + 90), rng)
            if bill.stamped:
                rgba = img.convert("RGBA")
                _draw_stamp(rgba, (900, y + 120), rng)
                img = rgba.convert("RGB")
                draw = ImageDraw.Draw(img)
        _footer(draw, *BILL_SIZE, case.case_id)
        images.append(img)
    return images


def _truth(case: Case, bill_ids: list[str]) -> PackTruth:
    bill = case.bill
    discharge = case.bill_discharge or case.discharge
    pages: dict[str, dict[str, str]] = {
        "p1_discharge_summary": {
            "patient_name": case.patient,
            "admission_date": case.admission,
            "discharge_date": case.discharge,
            "diagnosis": case.diagnosis,
            "onset": case.onset,
            "hospital_stamp": "yes" if case.stamped else "no",
            "doctor_signature": "yes" if case.signed else "no",
        }
    }
    history = {"p1_discharge_summary": list(case.history)}
    bill_lines: dict[str, list[list[str]]] = {}
    chunks = _split(bill.lines, bill.pages)
    for index, (page_id, chunk) in enumerate(zip(bill_ids, chunks, strict=True)):
        fields: dict[str, str] = {}
        if index == 0:
            fields |= {
                "bill_date": discharge,
                "admission_date": case.admission,
                "discharge_date": discharge,
                "room_rent_per_day": str(bill.rent_per_day),
                "room_days": str(bill.days),
            }
        if index == len(chunks) - 1:
            fields |= {"total": str(bill.total), "hospital_stamp": "yes" if bill.stamped else "no"}
        pages[page_id] = fields
        history[page_id] = []
        bill_lines[page_id] = [[d, str(a)] for d, a in chunk]
    issues = [PlantedIssue(kind, page, fld) for kind, page, fld in case.expected]
    return PackTruth(case.case_id, "render", pages, history, issues, bill_lines)


def build(card_path: Path, out_dir: Path, seed: int = 11) -> list[PackTruth]:
    """Write one pack per case: the card, the bill page(s), pack.json and truth.json."""
    with Image.open(card_path) as opened:
        card = opened.convert("RGB")
    if card.size != CARD_SIZE:
        raise ValueError(f"{card_path} is {card.size}; render the card at 150 dpi ({CARD_SIZE})")
    truths = []
    for case in CASES:
        rng = random.Random(f"{seed}-{case.case_id}")
        pack = out_dir / case.case_id
        pack.mkdir(parents=True, exist_ok=True)
        refs = [
            PageRef("p1_discharge_summary", DocKind.DISCHARGE_SUMMARY, "p1_discharge_summary.png")
        ]
        render_card(card, case, rng).save(pack / refs[0].image)
        bills = render_bill(case, rng)
        bill_ids = ["p2_bill"] if len(bills) == 1 else [f"p{2 + i}_bill" for i in range(len(bills))]
        for page_id, image in zip(bill_ids, bills, strict=True):
            refs.append(PageRef(page_id, DocKind.BILL, f"{page_id}.png"))
            image.save(pack / f"{page_id}.png")
        dump(PackManifest(case.case_id, refs, POLICY_UIN), pack / "pack.json")
        truth = _truth(case, bill_ids)
        dump(truth, pack / "truth.json")
        truths.append(truth)
    return truths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m daava_darpan.synth.forms",
        description="Fictional claim packs on a published discharge card, with expected issues.",
    )
    parser.add_argument("--card", type=Path, required=True, help=f"card page PNG ({CARD_SOURCE})")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args(argv)
    truths = build(args.card, args.out, args.seed)
    planted = sum(len(t.issues) for t in truths)
    print(f"cases={len(truths)} issues={planted} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
