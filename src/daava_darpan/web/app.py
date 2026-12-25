"""What the web pages ask for, answered without any HTTP: sample families, policies, checks.

Sample families are synthetic packs generated on first use with the same seed and count as the
GPU run, so recordings from that run replay on them byte for byte. Without recordings each page
is read from its pack's answer key, and every response says which of the three it was.
"""

from __future__ import annotations

import base64
import binascii
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path

from ..check import KIND_NAMES, InputError, resolve_policy
from ..pipeline import Reader, check_pack, photo_pages, read_pages
from ..policy import POLICY_DIR, load_policy, policy_for
from ..report import DOC_LABELS, NOTHING, SECTIONS, render_report
from ..rules import ACCURACY_NOTE
from ..schema import (
    DocKind,
    Flag,
    PackManifest,
    PageReading,
    PageRef,
    Policy,
    Status,
    load_manifest,
    load_truth,
)

SAMPLE_SEED = 7
SAMPLE_COUNT = 30  # same as the GPU run, so its recordings match these images
MAX_PHOTOS = 12
MAX_PHOTO_BYTES = 8 * 1024 * 1024
PHOTO_SUFFIXES = {b"\x89PNG": ".png", b"\xff\xd8\xff": ".jpg"}

# How a response's readings were made; shown on every report.
MODES = {
    "answer_key": (
        "Sample reading. These pages are synthetic, and their values come from each pack's"
        " answer key, so the checks can be tried without a GPU. A real reading can disagree"
        " with itself or fail to read a field; this one never does."
    ),
    "recorded": (
        "Recorded reading. Patram 1.5 read these pages earlier on a GPU; its raw answers are"
        " replayed here through the same two-read gate."
    ),
    "live": "Live reading. Patram 1.5 read these pages just now, each one twice.",
}
FIELD_LABELS = {
    "patient_name": "Patient name",
    "admission_date": "Admission date",
    "discharge_date": "Discharge date",
    "diagnosis": "Diagnosis",
    "onset": "Duration or onset",
    "hospital_stamp": "Hospital stamp",
    "doctor_signature": "Doctor's signature",
    "bill_date": "Bill date",
    "total": "Bill total",
    "room_rent_per_day": "Room rent a day",
    "room_days": "Room days",
    "prescription_date": "Prescription date",
}


class WebInputError(InputError):
    """A request the app refuses, with a sentence the page can show as is."""


def _clause_json(policy: Policy, clause_id: str | None) -> dict | None:
    clause = next((c for c in policy.clauses.values() if c.clause_id == clause_id), None)
    if clause is None:
        return None
    return {"id": clause.clause_id, "title": clause.title, "page": clause.page, "text": clause.text}


def policy_json(policy: Policy) -> dict:
    return {
        "uin": policy.uin,
        "insurer": policy.insurer,
        "product": policy.product,
        "start_date": policy.start_date,
        "first_inception_date": policy.first_inception_date,
        "room_rent_limit_per_day": policy.room_rent_limit_per_day,
        "ped_waiting_months": policy.ped_waiting_months,
        "declared_conditions": list(policy.declared_conditions),
        "clauses": [_clause_json(policy, c.clause_id) for c in policy.clauses.values()],
    }


def shipped_policies() -> list[dict]:
    return [policy_json(load_policy(p)) for p in sorted(POLICY_DIR.glob("*.yaml"))]


def page_labels(pages: Sequence[PageRef]) -> dict[str, str]:
    return {p.page_id: f"{DOC_LABELS[p.kind]}, page {i}" for i, p in enumerate(pages, 1)}


def flag_json(flag: Flag, policy: Policy, labels: dict[str, str]) -> dict:
    evidence = flag.evidence
    # A bare "yes"/"no" is the normalised answer, not text from the paper (as in the report).
    if evidence and evidence.strip().casefold() in ("yes", "no"):
        evidence = ""
    return {
        "kind": flag.kind.value,
        "group": flag.group.value,
        "page_id": flag.page_id,
        "page_label": labels.get(flag.page_id, flag.page_id),
        "field": flag.field,
        "evidence": evidence,
        "reason": flag.reason,
        "clause": _clause_json(policy, flag.clause_id),
    }


def readings_json(readings: Sequence[PageReading], labels: dict[str, str]) -> list[dict]:
    """Every value with its gate status and the raw reads behind it: the audit trail."""

    def value(name: str, val) -> dict:
        return {
            "field": name,
            "label": FIELD_LABELS.get(name, name.replace("_", " ").capitalize()),
            "text": val.text,
            "status": val.status.value,
            "reads": list(val.reads),
        }

    out = []
    for page in readings:
        out.append(
            {
                "page_id": page.page_id,
                "label": labels.get(page.page_id, page.page_id),
                "kind": page.kind.value,
                "fields": [value(n, v) for n, v in page.fields.items()],
                "history_lines": [value("history", v) for v in page.history_lines],
                "bill_lines": [
                    value(line.description, line.amount) | {"label": line.description}
                    for line in page.bill_lines
                ],
            }
        )
    return out


def _status_counts(readings: Sequence[PageReading]) -> dict[str, int]:
    counts = {s.value: 0 for s in Status}
    for page in readings:
        values = [*page.fields.values(), *page.history_lines]
        values += [line.amount for line in page.bill_lines]
        for val in values:
            counts[val.status.value] += 1
    return counts


def result_json(
    readings: Sequence[PageReading],
    flags: Sequence[Flag],
    policy: Policy,
    pages: Sequence[PageRef],
    mode: str,
) -> dict:
    labels = page_labels(pages)
    order = {p.page_id: i for i, p in enumerate(pages)}
    sections = []
    for group, heading, count_label, css in SECTIONS:
        items = sorted(
            (f for f in flags if f.group is group), key=lambda f: order.get(f.page_id, 0)
        )
        sections.append(
            {
                "group": group.value,
                "heading": heading,
                "count_label": count_label,
                "tone": css,
                "flags": [flag_json(f, policy, labels) for f in items],
            }
        )
    return {
        "mode": mode,
        "mode_note": MODES[mode],
        "policy": policy_json(policy),
        "pages": [
            {"page_id": p.page_id, "kind": p.kind.value, "label": labels[p.page_id]} for p in pages
        ],
        "sections": sections,
        "flag_count": len(flags),
        "nothing_found": NOTHING if not flags else None,
        "statuses": _status_counts(readings),
        "readings": readings_json(readings, labels),
        "accuracy_note": ACCURACY_NOTE,
    }


def _issue_tags(truth_issues) -> list[str]:
    return sorted({i.kind.value for i in truth_issues})


class SampleLibrary:
    """The synthetic families a visitor can try, generated once into a folder."""

    def __init__(self, root: Path, count: int = SAMPLE_COUNT, seed: int = SAMPLE_SEED) -> None:
        self.root = Path(root)
        self.count = count
        self.seed = seed
        self._lock = threading.Lock()

    def ensure(self) -> None:
        with self._lock:
            if len(list(self.root.glob("pack_*/pack.json"))) >= self.count:
                return
            from ..synth import generate

            self.root.mkdir(parents=True, exist_ok=True)
            generate(self.root, n=self.count, seed=self.seed)

    def pack_dir(self, pack_id: str) -> Path:
        self.ensure()
        candidate = (self.root / pack_id).resolve()
        if candidate.parent != self.root.resolve() or not (candidate / "pack.json").is_file():
            raise WebInputError(f"no sample family called {pack_id!r}")
        return candidate

    def manifest(self, pack_id: str) -> PackManifest:
        return load_manifest(self.pack_dir(pack_id) / "pack.json")

    def listing(self) -> list[dict]:
        self.ensure()
        out = []
        for pack_json in sorted(self.root.glob("pack_*/pack.json")):
            pack_dir = pack_json.parent
            manifest = load_manifest(pack_json)
            truth = load_truth(pack_dir / "truth.json")
            name = next(
                (f["patient_name"] for f in truth.pages.values() if f.get("patient_name")), ""
            )
            policy = policy_for(manifest.policy_uin)
            out.append(
                {
                    "id": manifest.pack_id,
                    "patient": name,
                    "policy_uin": manifest.policy_uin,
                    "policy_product": policy.product,
                    "pages": [
                        {
                            "page_id": p.page_id,
                            "kind": p.kind.value,
                            "label": DOC_LABELS[p.kind],
                            "image": f"/samples/{manifest.pack_id}/{p.image}",
                        }
                        for p in manifest.pages
                    ],
                    "planted": _issue_tags(truth.issues),
                    # A degraded copy of another pack's pages, as the GPU run writes them.
                    "photo_copy": truth.condition != "render",
                }
            )
        return out


def featured(listing: list[dict], limit: int = 6) -> list[str]:
    """A few families that between them show every kind of planted issue, plus a clean one.

    Greedy set cover: each pick adds the most issue kinds not yet shown.
    """
    picked: list[str] = []
    seen: set[str] = set()
    pool = [s for s in listing if s["planted"] and not s.get("photo_copy")]
    while pool and len(picked) < limit - 1:
        best = max(pool, key=lambda s: (len(set(s["planted"]) - seen), -len(s["planted"])))
        if not set(best["planted"]) - seen:
            break
        picked.append(best["id"])
        seen |= set(best["planted"])
        pool.remove(best)
    clean = next((s["id"] for s in listing if not s["planted"] and not s.get("photo_copy")), None)
    if clean:
        picked.append(clean)
    return picked


class Checker:
    """Runs one check. Holds the reader setup chosen when the server starts."""

    def __init__(self, samples: SampleLibrary, recordings: Path | None = None, live=None) -> None:
        self.samples = samples
        self.recordings = recordings
        self.live = live  # a backend that reads images (PatramBackend wrapped for recording)
        self._gpu = threading.Lock()  # one model, one page at a time

    def _sample_reader(self) -> tuple[Reader, str]:
        from ..reader import GatedReader, RecordingStore, ReplayBackend

        if self.live is not None:
            return GatedReader(self.live), "live"
        if self.recordings is not None:
            return GatedReader(ReplayBackend(RecordingStore(self.recordings))), "recorded"
        from ..evaluate import OracleReader

        return OracleReader(), "answer_key"

    def check_sample(self, pack_id: str) -> dict:
        pack_dir = self.samples.pack_dir(pack_id)
        manifest = load_manifest(pack_dir / "pack.json")
        policy = policy_for(manifest.policy_uin)
        reader, mode = self._sample_reader()
        with self._gpu:
            readings = read_pages(pack_dir, manifest.pages, reader)
        flags = check_pack(readings, policy)
        return result_json(readings, flags, policy, manifest.pages, mode) | {"sample": pack_id}

    def sample_report_html(self, pack_id: str) -> str:
        pack_dir = self.samples.pack_dir(pack_id)
        manifest = load_manifest(pack_dir / "pack.json")
        policy = policy_for(manifest.policy_uin)
        reader, _ = self._sample_reader()
        with self._gpu:
            readings = read_pages(pack_dir, manifest.pages, reader)
        return render_report(check_pack(readings, policy), policy, manifest.pages)

    def check_photos(self, photos: list[dict], policy_text: str) -> dict:
        """photos: [{"kind": "summary", "data": base64}], in page order."""
        if not photos:
            raise WebInputError("Add at least one photo.")
        if len(photos) > MAX_PHOTOS:
            raise WebInputError(f"Add at most {MAX_PHOTOS} photos for one hospital stay.")
        if self.live is None and self.recordings is None:
            raise WebInputError(
                "Reading your own photos needs Patram 1.5 on a GPU. Start the app with --live on a"
                " GPU machine, or try a sample family here."
            )
        policy = resolve_policy(policy_text)
        kinds, blobs = [], []
        for i, photo in enumerate(photos, 1):
            kind = KIND_NAMES.get(str(photo.get("kind", "")).strip().lower())
            if kind is None:
                raise WebInputError(f"Photo {i}: choose summary, bill or prescription.")
            try:
                blob = base64.b64decode(str(photo.get("data", "")), validate=True)
            except (binascii.Error, ValueError):
                raise WebInputError(f"Photo {i} did not arrive whole; add it again.") from None
            if len(blob) > MAX_PHOTO_BYTES:
                raise WebInputError(f"Photo {i} is over 8 MB; take it again at a lower size.")
            suffix = next(
                (s for magic, s in PHOTO_SUFFIXES.items() if blob.startswith(magic)), None
            )
            if suffix is None:
                raise WebInputError(f"Photo {i} is not a JPEG or PNG.")
            kinds.append(kind)
            blobs.append((blob, suffix))

        from ..reader import GatedReader, MissingRecording, RecordingStore, ReplayBackend

        with tempfile.TemporaryDirectory(prefix="daava-") as tmp:
            paths = []
            for i, (blob, suffix) in enumerate(blobs, 1):
                path = Path(tmp) / f"photo_{i}{suffix}"
                path.write_bytes(blob)
                paths.append(path)
            pages = photo_pages(paths, kinds)
            if self.live is not None:
                reader, mode = GatedReader(self.live), "live"
            else:
                store = RecordingStore(self.recordings)
                reader, mode = GatedReader(ReplayBackend(store)), "recorded"
            try:
                with self._gpu:
                    readings = read_pages(Path(), pages, reader)
            except MissingRecording:
                raise WebInputError(
                    "These photos were never read on a GPU, so there is nothing to replay. Start"
                    " the app with --live on a GPU machine to read them."
                ) from None
        flags = check_pack(readings, policy)
        shown = [PageRef(p.page_id, p.kind, f"photo {i}") for i, p in enumerate(pages, 1)]
        return result_json(readings, flags, policy, shown, mode)


def doc_kinds() -> list[dict]:
    """The three kinds a visitor picks per photo, by the short names check.py accepts."""
    order = ("summary", "bill", "prescription")
    return [{"value": k, "label": DOC_LABELS[KIND_NAMES[k]]} for k in order]


__all__ = [
    "Checker",
    "DocKind",
    "SampleLibrary",
    "WebInputError",
    "doc_kinds",
    "featured",
    "shipped_policies",
]
