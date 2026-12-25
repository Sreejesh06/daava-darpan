"""Whole pipeline on generated packs, replaying recordings that answer exactly what the page says.

With a perfect reader, clean packs must raise no flag and every planted issue must be caught.
A failure here means the generator, reader, rules and evaluator disagree with each other.
"""

import json
from pathlib import Path

from daava_darpan.evaluate import evaluate
from daava_darpan.reader import GatedReader, RecordingStore, ReplayBackend
from daava_darpan.reader.prompts import SIGNATURE_PROMPT, prompts_for
from daava_darpan.schema import DocKind, load_manifest, load_truth
from daava_darpan.synth import generate


def _write_oracle_recordings(packs: Path, store: RecordingStore) -> None:
    for pack_dir in sorted(p for p in packs.iterdir() if p.is_dir()):
        manifest = load_manifest(pack_dir / "pack.json")
        truth = load_truth(pack_dir / "truth.json")
        for page in manifest.pages:
            fields = truth.pages[page.page_id]
            history = truth.history_lines.get(page.page_id, [])
            bill = truth.bill_lines.get(page.page_id, [])
            read_a: dict = dict(fields)
            lines = [f"{k}: {v}" for k, v in fields.items()]
            if page.kind is DocKind.DISCHARGE_SUMMARY:
                read_a["history_lines"] = history
                lines += [f"history: {h}" for h in history]
            if page.kind is DocKind.BILL:
                read_a["bill_lines"] = [{"description": d, "amount": a} for d, a in bill]
                lines += [f"item: {d} | {a}" for d, a in bill]
            spec_a, spec_b = prompts_for(page.kind)
            image = pack_dir / page.image
            store.put(image, spec_a.prompt_id, spec_a.text, json.dumps(read_a))
            store.put(image, spec_b.prompt_id, spec_b.text, "\n".join(lines))
            if "doctor_signature" in fields:
                signed = fields["doctor_signature"].capitalize()
                store.put(image, SIGNATURE_PROMPT.prompt_id, SIGNATURE_PROMPT.text, f"{signed}.")


def test_perfect_reader_catches_every_planted_issue_and_nothing_else(tmp_path):
    packs = tmp_path / "packs"
    generate(packs, n=24, seed=7)
    store = RecordingStore(tmp_path / "oracle.jsonl")
    _write_oracle_recordings(packs, store)

    metrics = evaluate(packs, GatedReader(ReplayBackend(store)), n_boot=200)
    overall = metrics["overall"]

    assert overall["issue_recall"]["value"] == 1.0
    assert overall["false_flag_pack_rate"]["value"] == 0.0
    assert overall["wrong_among_accepted"]["value"] == 0.0
    assert overall["coverage"]["value"] == 1.0


def test_heldout_wording_runs_end_to_end_with_recall_left_unpinned(tmp_path):
    """Held-out recall is a measurement to report, so only the reader side is pinned here."""
    packs = tmp_path / "packs"
    generate(packs, n=24, seed=7, heldout=True)
    store = RecordingStore(tmp_path / "oracle.jsonl")
    _write_oracle_recordings(packs, store)

    overall = evaluate(packs, GatedReader(ReplayBackend(store)), n_boot=50)["overall"]

    assert 0.0 <= overall["issue_recall"]["value"] <= 1.0
    assert overall["wrong_among_accepted"]["value"] == 0.0
    assert overall["coverage"]["value"] == 1.0
