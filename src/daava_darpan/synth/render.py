"""Render synthetic hospital claim pages as A4 150 dpi PNG images using Pillow."""

from __future__ import annotations

import dataclasses
import math
import random
from datetime import datetime
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from ..schema import FIELDS, DocKind
from .content import (
    HOSPITAL_NAME,
    HOSPITAL_SUBTITLE,
    PageContent,
    format_inr,
)

PAGE_WIDTH = 1240
PAGE_HEIGHT = 1754
MARGIN_X = 90
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN_X

PAPER_BG = (252, 252, 250)
INK_DARK = (24, 28, 34)
INK_MUTED = (90, 96, 106)
RULE_COLOR = (175, 182, 192)
HEADER_FILL = (238, 242, 248)
STAMP_RED = (182, 36, 42, 205)
PEN_BLUE = (24, 48, 128)

WATERMARK_TEXT = "SYNTHETIC SAMPLE"
FOOTER_TEXT = "Synthetic document for testing. Not a medical record."


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def _rupee_width(font_size: int) -> int:
    return max(8, int(round(font_size * 0.62)))


def _draw_rupee_glyph(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    font_size: int,
    fill: tuple[int, int, int],
) -> float:
    """Draw a vector ₹ glyph because Pillow's bundled default font lacks U+20B9."""
    # shortcut: vector stroke ₹ for Pillow default font; drop if a bundled Unicode TTF is added.
    w = _rupee_width(font_size)
    stroke = max(1, round(font_size / 11))
    top = y + font_size * 0.24
    mid = y + font_size * 0.45
    bot = y + font_size * 0.88
    curve_bot = y + font_size * 0.63

    # Top and middle horizontal bars.
    draw.line([(x, top), (x + w, top)], fill=fill, width=stroke)
    draw.line([(x, mid), (x + w * 0.92, mid)], fill=fill, width=stroke)
    # Curved bowl on the right side connecting top to curve_bot.
    arc_pts = [
        (x + w * 0.25, top),
        (x + w * 0.68, top + (curve_bot - top) * 0.22),
        (x + w * 0.72, top + (curve_bot - top) * 0.58),
        (x + w * 0.52, curve_bot),
        (x + w * 0.12, curve_bot),
    ]
    draw.line(arc_pts, fill=fill, width=stroke)
    # Diagonal leg from the bowl to the baseline.
    draw.line([(x + w * 0.14, curve_bot), (x + w * 0.78, bot)], fill=fill, width=stroke)
    return float(w + max(2, stroke))


def _text_width(text: str, font: ImageFont.FreeTypeFont) -> float:
    if "₹" not in text:
        return font.getlength(text)
    size = int(getattr(font, "size", 20))
    step = _rupee_width(size) + max(2, round(size / 11))
    parts = text.split("₹")
    return sum(font.getlength(p) for p in parts) + step * (len(parts) - 1)


def _draw_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int] = INK_DARK,
) -> None:
    if "₹" not in text:
        draw.text(xy, text, font=font, fill=fill)
        return
    x, y = xy
    size = int(getattr(font, "size", 20))
    parts = text.split("₹")
    for idx, part in enumerate(parts):
        if part:
            draw.text((x, y), part, font=font, fill=fill)
            x += font.getlength(part)
        if idx < len(parts) - 1:
            x += _draw_rupee_glyph(draw, x, y, size, fill)


def _draw_centered(
    draw: ImageDraw.ImageDraw,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int] = INK_DARK,
) -> None:
    w = _text_width(text, font)
    _draw_text(draw, ((PAGE_WIDTH - w) / 2, y), text, font, fill)


def _draw_header(draw: ImageDraw.ImageDraw, title: str) -> int:
    y = 70
    _draw_centered(draw, y, HOSPITAL_NAME.upper(), _font(32), INK_DARK)
    y += 44
    _draw_centered(draw, y, HOSPITAL_SUBTITLE, _font(15), INK_MUTED)
    y += 30
    draw.line([(MARGIN_X, y), (PAGE_WIDTH - MARGIN_X, y)], fill=INK_DARK, width=2)
    draw.line([(MARGIN_X, y + 5), (PAGE_WIDTH - MARGIN_X, y + 5)], fill=RULE_COLOR, width=1)
    y += 22

    box_h = 46
    draw.rectangle(
        [(MARGIN_X, y), (PAGE_WIDTH - MARGIN_X, y + box_h)],
        fill=HEADER_FILL,
        outline=RULE_COLOR,
        width=1,
    )
    _draw_centered(draw, y + 10, title, _font(22), INK_DARK)
    return y + box_h + 28


def _draw_fields_grid(
    draw: ImageDraw.ImageDraw,
    y: int,
    rows: list[tuple[str, str]],
) -> int:
    label_font = _font(19)
    val_font = _font(20)
    label_w = 270
    row_h = 40
    for label, value in rows:
        _draw_text(draw, (MARGIN_X + 10, y + 8), f"{label}:", label_font, INK_MUTED)
        _draw_text(draw, (MARGIN_X + label_w, y + 8), value, val_font, INK_DARK)
        draw.line(
            [(MARGIN_X, y + row_h), (PAGE_WIDTH - MARGIN_X, y + row_h)],
            fill=(226, 230, 236),
            width=1,
        )
        y += row_h
    return y + 24


def _draw_section_heading(draw: ImageDraw.ImageDraw, y: int, heading: str) -> int:
    draw.rectangle(
        [(MARGIN_X, y), (PAGE_WIDTH - MARGIN_X, y + 34)],
        fill=(244, 246, 250),
        outline=RULE_COLOR,
        width=1,
    )
    _draw_text(draw, (MARGIN_X + 12, y + 6), heading, _font(19), INK_DARK)
    return y + 46


def _draw_stamp(img: Image.Image, center: tuple[int, int], rng: random.Random) -> None:
    size = 210
    stamp = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sd = ImageDraw.Draw(stamp)
    c = size // 2
    sd.ellipse([(8, 8), (size - 8, size - 8)], outline=STAMP_RED, width=4)
    sd.ellipse([(16, 16), (size - 16, size - 16)], outline=STAMP_RED, width=2)
    sd.ellipse([(36, 36), (size - 36, size - 36)], outline=STAMP_RED, width=1)

    lines = (
        ("SAMPLE", 46, 14),
        ("MULTISPECIALITY", 74, 12),
        ("HOSPITAL", 95, 16),
        ("TEST CITY", 121, 13),
        ("* VERIFIED *", 145, 13),
    )
    for text, ly, fsize in lines:
        f = _font(fsize)
        tw = f.getlength(text)
        sd.text((c - tw / 2, ly), text, font=f, fill=STAMP_RED)

    angle = rng.uniform(-14.0, 14.0)
    stamp = stamp.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)
    top_left = (center[0] - size // 2, center[1] - size // 2)
    img.paste(stamp, top_left, stamp)


def _draw_signature(draw: ImageDraw.ImageDraw, origin: tuple[int, int], rng: random.Random) -> None:
    ox, oy = origin
    phase = rng.uniform(0.0, math.tau)
    tall = rng.uniform(24.0, 32.0)
    # Initial tall capital loop followed by tapering cursive strokes.
    points: list[tuple[float, float]] = [
        (ox, oy + 6),
        (ox + 14, oy - tall),
        (ox + 26, oy - tall * 0.85),
        (ox + 12, oy + 10),
        (ox + 34, oy - 12),
    ]
    for step in range(36):
        t = step / 35.0
        x = ox + 36 + t * 145 + math.sin(step * 0.72 + phase) * 8.0 * (1.0 - 0.5 * t)
        decay = 1.0 - 0.65 * t
        y = (
            oy
            + math.sin(step * 0.62 + phase) * 14.0 * decay
            + math.cos(step * 1.15 + phase) * 5.0 * decay
        )
        points.append((x, y))
    draw.line(points, fill=PEN_BLUE, width=3, joint="curve")
    # Pen underline flourish.
    flourish = [
        (ox + 14, oy + 20),
        (ox + 95, oy + 15 + rng.uniform(-3, 3)),
        (ox + 178, oy + 19 + rng.uniform(-3, 3)),
    ]
    draw.line(flourish, fill=PEN_BLUE, width=2)


def _draw_auth_block(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    y: int,
    *,
    show_stamp_area: bool,
    has_stamp: bool,
    show_sig_area: bool,
    has_sig: bool,
    doctor_name: str,
    rng: random.Random,
) -> None:
    label_font = _font(17)
    if show_stamp_area:
        stamp_cx = MARGIN_X + 145
        stamp_cy = y + 85
        if has_stamp:
            _draw_stamp(img, (stamp_cx, stamp_cy), rng)
        draw.line([(MARGIN_X + 20, y + 185), (MARGIN_X + 270, y + 185)], fill=RULE_COLOR, width=1)
        _draw_text(draw, (MARGIN_X + 55, y + 193), "Hospital Seal / Stamp", label_font, INK_MUTED)

    if show_sig_area:
        sig_x = PAGE_WIDTH - MARGIN_X - 250
        if has_sig:
            _draw_signature(draw, (sig_x + 20, y + 135), rng)
        draw.line(
            [(sig_x, y + 185), (PAGE_WIDTH - MARGIN_X - 10, y + 185)],
            fill=RULE_COLOR,
            width=1,
        )
        _draw_text(draw, (sig_x + 15, y + 193), doctor_name, label_font, INK_DARK)
        _draw_text(draw, (sig_x + 15, y + 216), "Doctor Signature", _font(15), INK_MUTED)


@lru_cache(maxsize=1)
def _watermark_layer() -> Image.Image:
    wm = Image.new("RGBA", (PAGE_WIDTH, PAGE_HEIGHT), (0, 0, 0, 0))
    wd = ImageDraw.Draw(wm)
    wf = _font(76)
    tw = wf.getlength(WATERMARK_TEXT)
    wd.text(
        ((PAGE_WIDTH - tw) / 2, (PAGE_HEIGHT - 80) / 2),
        WATERMARK_TEXT,
        font=wf,
        fill=(140, 148, 162, 34),
    )
    return wm.rotate(34, resample=Image.Resampling.BICUBIC, expand=False)


def _apply_watermark_and_footer(img: Image.Image) -> Image.Image:
    composed = Image.alpha_composite(img.convert("RGBA"), _watermark_layer()).convert("RGB")
    draw = ImageDraw.Draw(composed)
    footer_y = PAGE_HEIGHT - 68
    draw.line([(MARGIN_X, footer_y), (PAGE_WIDTH - MARGIN_X, footer_y)], fill=RULE_COLOR, width=1)
    _draw_centered(draw, footer_y + 12, FOOTER_TEXT, _font(15), INK_MUTED)
    return composed


def _render_discharge_summary(img: Image.Image, page: PageContent, rng: random.Random) -> None:
    draw = ImageDraw.Draw(img)
    y = _draw_header(draw, "DISCHARGE SUMMARY")
    f = page.fields
    y = _draw_fields_grid(
        draw,
        y,
        [
            ("Patient Name", f["patient_name"]),
            ("Admission Date", f["admission_date"]),
            ("Discharge Date", f["discharge_date"]),
            ("Primary Diagnosis", f["diagnosis"]),
            ("Duration / Onset", f["onset"]),
        ],
    )

    y = _draw_section_heading(draw, y, "PAST HISTORY")
    body_font = _font(20)
    for line in page.history_lines:
        _draw_text(draw, (MARGIN_X + 18, y), f"- {line}", body_font, INK_DARK)
        y += 34
    y += 28

    y = _draw_section_heading(draw, y, "HOSPITAL COURSE")
    course_lines = (
        "Patient was admitted, evaluated, and managed as per inpatient clinical protocol.",
        "Vital parameters remained stable and patient was discharged with follow-up advice.",
    )
    for line in course_lines:
        _draw_text(draw, (MARGIN_X + 14, y), line, _font(18), INK_DARK)
        y += 30

    _draw_auth_block(
        img,
        draw,
        max(y + 120, 1290),
        show_stamp_area=True,
        has_stamp=f["hospital_stamp"] == "yes",
        show_sig_area=True,
        has_sig=f["doctor_signature"] == "yes",
        doctor_name=page.extras.get("doctor_name", "Dr. S. Sample, MD"),
        rng=rng,
    )


def _render_bill(img: Image.Image, page: PageContent, rng: random.Random) -> None:
    draw = ImageDraw.Draw(img)
    y = _draw_header(draw, "FINAL HOSPITAL BILL")
    f = page.fields
    rows = [
        ("Patient Name", page.extras.get("patient_name", "")),
        ("Bill Date", f["bill_date"]),
        ("Admission Date", f["admission_date"]),
        ("Discharge Date", f["discharge_date"]),
        ("Room Rent / Day", format_inr(int(f["room_rent_per_day"]))),
        ("Room Days", f["room_days"]),
    ]
    y = _draw_fields_grid(draw, y, [(k, v) for k, v in rows if v])

    y = _draw_section_heading(draw, y, "ITEMIZED CHARGES")
    col_sno = MARGIN_X
    col_desc = MARGIN_X + 80
    col_amt = PAGE_WIDTH - MARGIN_X - 240
    col_right = PAGE_WIDTH - MARGIN_X
    row_h = 44

    # Table header row.
    draw.rectangle([(col_sno, y), (col_right, y + row_h)], fill=HEADER_FILL, outline=RULE_COLOR)
    draw.line([(col_desc, y), (col_desc, y + row_h)], fill=RULE_COLOR, width=1)
    draw.line([(col_amt, y), (col_amt, y + row_h)], fill=RULE_COLOR, width=1)
    hfont = _font(18)
    _draw_text(draw, (col_sno + 14, y + 11), "S.No", hfont, INK_DARK)
    _draw_text(draw, (col_desc + 14, y + 11), "Particulars", hfont, INK_DARK)
    _draw_text(draw, (col_amt + 16, y + 11), "Amount (INR)", hfont, INK_DARK)
    y += row_h

    rfont = _font(18)
    for idx, (desc, amount) in enumerate(page.bill_lines, start=1):
        draw.rectangle([(col_sno, y), (col_right, y + row_h)], outline=RULE_COLOR)
        draw.line([(col_desc, y), (col_desc, y + row_h)], fill=RULE_COLOR, width=1)
        draw.line([(col_amt, y), (col_amt, y + row_h)], fill=RULE_COLOR, width=1)
        _draw_text(draw, (col_sno + 20, y + 11), str(idx), rfont, INK_DARK)
        _draw_text(draw, (col_desc + 14, y + 11), desc, rfont, INK_DARK)
        amt_text = format_inr(amount)
        amt_w = _text_width(amt_text, rfont)
        _draw_text(draw, (col_right - 16 - amt_w, y + 11), amt_text, rfont, INK_DARK)
        y += row_h

    # Total row.
    draw.rectangle(
        [(col_sno, y), (col_right, y + row_h + 4)],
        fill=HEADER_FILL,
        outline=INK_DARK,
        width=2,
    )
    draw.line([(col_amt, y), (col_amt, y + row_h + 4)], fill=INK_DARK, width=1)
    tfont = _font(20)
    _draw_text(draw, (col_desc + 14, y + 11), "TOTAL BILL AMOUNT", tfont, INK_DARK)
    total_text = format_inr(int(f["total"]))
    total_w = _text_width(total_text, tfont)
    _draw_text(draw, (col_right - 16 - total_w, y + 11), total_text, tfont, INK_DARK)
    y += row_h + 40

    _draw_auth_block(
        img,
        draw,
        max(y + 40, 1290),
        show_stamp_area=True,
        has_stamp=f["hospital_stamp"] == "yes",
        show_sig_area=False,
        has_sig=False,
        doctor_name="",
        rng=rng,
    )


def _render_prescription(img: Image.Image, page: PageContent, rng: random.Random) -> None:
    draw = ImageDraw.Draw(img)
    y = _draw_header(draw, "DISCHARGE PRESCRIPTION")
    f = page.fields
    rows = [
        ("Patient Name", page.extras.get("patient_name", "")),
        ("Prescription Date", f["prescription_date"]),
    ]
    y = _draw_fields_grid(draw, y, [(k, v) for k, v in rows if v])

    y = _draw_section_heading(draw, y, "Rx / MEDICATIONS ADVISED")
    meds = [m for m in page.extras.get("medications", "").splitlines() if m.strip()]
    mfont = _font(20)
    for idx, med in enumerate(meds, start=1):
        _draw_text(draw, (MARGIN_X + 18, y), f"{idx}. {med}", mfont, INK_DARK)
        y += 42

    _draw_auth_block(
        img,
        draw,
        max(y + 180, 1290),
        show_stamp_area=False,
        has_stamp=False,
        show_sig_area=True,
        has_sig=f["doctor_signature"] == "yes",
        doctor_name=page.extras.get("doctor_name", "Dr. S. Sample, MD"),
        rng=rng,
    )


# Hospitals print dates in many ways; truth stays DD/MM/YYYY and the reader must normalise.
DATE_STYLES = (
    "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d-%b-%Y", "%d %b %Y", "%d/%m/%y",
    "%d/%m/%Y %I:%M %p", "%Y-%m-%d",
)  # fmt: skip
_DATE_FIELDS = ("admission_date", "discharge_date", "bill_date", "prescription_date")


def _restyle_dates(page: PageContent, style: str) -> PageContent:
    fields = dict(page.fields)
    for name in _DATE_FIELDS:
        if name in fields:
            fields[name] = datetime.strptime(fields[name], "%d/%m/%Y").strftime(style)
    return dataclasses.replace(page, fields=fields)


def render_page(page: PageContent, seed: int = 0) -> Image.Image:
    """Render a PageContent into a 1240x1754 RGB Pillow image."""
    missing = set(FIELDS[page.kind]) - set(page.fields)
    if missing:
        raise ValueError(f"{page.page_id}: missing fields {sorted(missing)}")
    page = _restyle_dates(page, random.Random(seed ^ 0xDA7E).choice(DATE_STYLES))

    rng = random.Random(seed)
    img = Image.new("RGB", (PAGE_WIDTH, PAGE_HEIGHT), PAPER_BG)
    if page.kind is DocKind.DISCHARGE_SUMMARY:
        _render_discharge_summary(img, page, rng)
    elif page.kind is DocKind.BILL:
        _render_bill(img, page, rng)
    elif page.kind is DocKind.PRESCRIPTION:
        _render_prescription(img, page, rng)
    else:
        raise ValueError(f"unsupported DocKind: {page.kind}")
    return _apply_watermark_and_footer(img)
