"""Two independent prompts per document kind, phrased the way Patram 1.5 was tuned to be asked.

Read A uses the model card's key-value template ("Extract the {fields} as JSON."). Read B asks the
same thing as a plain question with `label: value` lines, so the two reads share no wording beyond
the field labels.

The doctor's signature is asked as a question of its own. Inside the field list, Patram answered
"yes" for a blank signature line under a printed name on both reads; asked on its own, pointing at
the space above the printed name, it told signed from unsigned on every page tried.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..schema import FIELDS, DocKind

# What each field is called when asking the model; the parser maps these labels back to fields.
LABELS: dict[str, str] = {
    "patient_name": "patient name",
    "admission_date": "admission date",
    "discharge_date": "discharge date",
    "diagnosis": "diagnosis",
    "onset": "duration of symptoms",
    "hospital_stamp": "hospital stamp present (yes or no)",
    "doctor_signature": "doctor signature present (yes or no)",
    "bill_date": "bill date",
    "total": "total amount",
    "room_rent_per_day": "room rent per day",
    "room_days": "number of room days",
    "prescription_date": "prescription date",
}
HISTORY_LABEL = "past history lines"
BILL_ITEMS_LABEL = "bill items with description and amount"


@dataclass(frozen=True)
class PromptSpec:
    """An identified prompt sent to a reader backend."""

    prompt_id: str
    text: str


SIGNATURE_PROMPT = PromptSpec(
    prompt_id="signature.question.v1",
    text=(
        "Look at the space above the doctor's printed name at the bottom of this page. Is there a"
        " handwritten signature in pen ink there? A printed name or the caption Doctor Signature"
        " does not count. Answer yes or no."
    ),
)


# Asked once per photo when the family does not say which paper it is.
KIND_PROMPT = PromptSpec(
    prompt_id="page.kind.v1",
    text=(
        "What kind of document is this page? Answer with exactly one of: discharge summary,"
        " hospital bill, prescription, other."
    ),
)


def _labels(kind: DocKind) -> list[str]:
    labels = [LABELS[name] for name in FIELDS[kind]]
    if kind is DocKind.DISCHARGE_SUMMARY:
        labels.append(HISTORY_LABEL)
    elif kind is DocKind.BILL:
        labels.append(BILL_ITEMS_LABEL)
    return labels


def _key_value_prompt(kind: DocKind) -> PromptSpec:
    *rest, last = _labels(kind)
    text = (
        f"Extract the {', '.join(rest)} and {last} as JSON."
        " If a value cannot be read, write exactly unreadable as its value."
    )
    return PromptSpec(prompt_id=f"{kind.value}.json.v3", text=text)


def _question_prompt(kind: DocKind) -> PromptSpec:
    asked = ", ".join(LABELS[name] for name in FIELDS[kind])
    text = f"What are the {asked} on this page? Answer one per line as label: value."
    if kind is DocKind.DISCHARGE_SUMMARY:
        text += " Then write each past history line as history: <the line as written>."
    elif kind is DocKind.BILL:
        text += " Then write each bill item as item: <description> | <amount>."
    text += " If a value cannot be read, write unreadable instead of guessing."
    return PromptSpec(prompt_id=f"{kind.value}.lines.v3", text=text)


def prompts_for(kind: DocKind) -> tuple[PromptSpec, PromptSpec]:
    """Return the (read_a_json, read_b_lines) prompt pair for a document kind."""
    return _key_value_prompt(kind), _question_prompt(kind)


def all_prompts_for(kind: DocKind) -> tuple[PromptSpec, ...]:
    """Every prompt a page of this kind is sent: both reads, then the signature question if any."""
    extra = (SIGNATURE_PROMPT,) if "doctor_signature" in FIELDS[kind] else ()
    return (*prompts_for(kind), *extra)
