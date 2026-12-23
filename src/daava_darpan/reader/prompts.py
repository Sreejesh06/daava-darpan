"""Dual independent prompts built from schema.FIELDS for each document kind."""

from __future__ import annotations

from dataclasses import dataclass

from ..schema import FIELDS, DocKind

_KIND_LABELS: dict[DocKind, str] = {
    DocKind.DISCHARGE_SUMMARY: "discharge summary",
    DocKind.BILL: "hospital bill",
    DocKind.PRESCRIPTION: "prescription",
}


@dataclass(frozen=True)
class PromptSpec:
    """An identified prompt sent to a reader backend."""

    prompt_id: str
    text: str


def _json_prompt(kind: DocKind) -> PromptSpec:
    fields = FIELDS[kind]
    label = _KIND_LABELS[kind]
    field_names = ", ".join(f'"{name}"' for name in fields)
    extras: list[str] = []
    if kind is DocKind.DISCHARGE_SUMMARY:
        extras.append(
            'Also include "history_lines": a JSON list of verbatim lines under past history, '
            "H/o, or known case of (empty list if none)."
        )
    elif kind is DocKind.BILL:
        extras.append(
            'Also include "bill_lines": a JSON list of {"description": string, "amount": string} '
            "objects for each charge line (empty list if none)."
        )
    extra_block = ("\n" + "\n".join(extras)) if extras else ""
    text = (
        f"Read this {label} page and return one JSON object only.\n"
        f"Include exactly these keys: {field_names}. Each value must be a string or null."
        f"{extra_block}\n"
        "Format dates as DD/MM/YYYY, amounts as whole rupees using digits only, "
        'and stamp/signature fields as "yes" or "no".\n'
        "Use null when the text cannot be read. Never guess."
    )
    return PromptSpec(prompt_id=f"{kind.value}.json.v1", text=text)


def _lines_prompt(kind: DocKind) -> PromptSpec:
    fields = FIELDS[kind]
    label = _KIND_LABELS[kind]
    template_lines = "\n".join(f"{name}: <value>" for name in fields)
    extras: list[str] = []
    if kind is DocKind.DISCHARGE_SUMMARY:
        extras.append(
            "For each verbatim line under past medical history, H/o, or known case of, "
            "add a line: history: <exact line>"
        )
    elif kind is DocKind.BILL:
        extras.append(
            "For each billed line item, add a line: item: <description> | <amount>"
        )
    extra_block = ("\n" + "\n".join(extras)) if extras else ""
    text = (
        f"Transcribe the requested values from this {label} image as plain `field_name: value` "
        "lines, one per line:\n"
        f"{template_lines}"
        f"{extra_block}\n"
        "Write dates as DD/MM/YYYY, amounts as whole-rupee digits only, "
        "and stamp or signature presence as yes or no.\n"
        "Write UNREADABLE whenever a value is illegible or absent. Do not guess."
    )
    return PromptSpec(prompt_id=f"{kind.value}.lines.v1", text=text)


def prompts_for(kind: DocKind) -> tuple[PromptSpec, PromptSpec]:
    """Return the (read_a_json, read_b_lines) prompt pair for a document kind."""
    return _json_prompt(kind), _lines_prompt(kind)
