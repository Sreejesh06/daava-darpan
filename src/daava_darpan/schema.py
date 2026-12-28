"""Types shared by every module. Change them here and nowhere else."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path


class Status(str, Enum):
    ACCEPT = "accept"  # two independent reads agree
    REVIEW = "review"  # reads disagree: a person must look
    ABSTAIN = "abstain"  # could not read; the value is never guessed


class DocKind(str, Enum):
    DISCHARGE_SUMMARY = "discharge_summary"
    BILL = "bill"
    PRESCRIPTION = "prescription"


# Scalar fields read from each kind of page. Dates are DD/MM/YYYY, amounts are rupee digits
# with paise only when non-zero ("1200", "1200.50"), stamp/signature fields are "yes" or "no".
FIELDS: dict[DocKind, tuple[str, ...]] = {
    DocKind.DISCHARGE_SUMMARY: (
        "patient_name",
        "admission_date",
        "discharge_date",
        "diagnosis",
        "onset",  # as written, e.g. "10 days" or "3 years"
        "hospital_stamp",
        "doctor_signature",
    ),
    DocKind.BILL: (
        "bill_date",
        "admission_date",
        "discharge_date",
        "total",
        "room_rent_per_day",
        "room_days",
        "hospital_stamp",
    ),
    DocKind.PRESCRIPTION: ("prescription_date", "doctor_signature"),
}


@dataclass(frozen=True)
class Value:
    text: str | None  # None only when status is ABSTAIN
    status: Status
    page_id: str
    reads: tuple[str | None, ...] = ()  # raw reads behind the value, kept for the audit trail


@dataclass(frozen=True)
class BillLine:
    description: str
    amount: Value
    # ACCEPT only when both reads give the same description; rules act on ACCEPT only.
    description_status: Status = Status.ACCEPT


@dataclass
class PageReading:
    page_id: str
    kind: DocKind
    fields: dict[str, Value]
    history_lines: list[Value] = field(default_factory=list)  # verbatim past-history lines
    bill_lines: list[BillLine] = field(default_factory=list)


@dataclass(frozen=True)
class Clause:
    clause_id: str  # as printed in the policy wording, e.g. "Excl04"
    title: str
    page: int | None  # page of the public policy wording PDF; None when not known
    text: str  # short excerpt shown next to a flag


@dataclass(frozen=True)
class Policy:
    uin: str
    insurer: str
    product: str
    start_date: str  # DD/MM/YYYY, from the family's own policy schedule
    room_rent_limit_per_day: int | None
    ped_waiting_months: int
    clauses: dict[str, Clause]  # keyed by topic: "ped", "room_rent", "investigation_only"
    # "Continuous cover since" on the schedule, ported cover included; None means start_date.
    first_inception_date: str | None = None  # DD/MM/YYYY
    declared_conditions: tuple[str, ...] = ()  # lower-case short names, e.g. "htn", "diabetes"


class FlagKind(str, Enum):
    PED_PHRASE = "ped_phrase"  # history line reads as a long-standing condition
    ONSET_BEFORE_POLICY = "onset_before_policy"
    DATE_MISMATCH = "date_mismatch"  # same date differs across pages
    MISSING_STAMP = "missing_stamp"
    MISSING_SIGNATURE = "missing_signature"
    BILL_TOTAL_MISMATCH = "bill_total_mismatch"
    ROOM_RENT_OVER_LIMIT = "room_rent_over_limit"
    INVESTIGATION_ONLY = "investigation_only"
    INITIAL_WAIT = "initial_wait"  # admitted in the first 30 days of cover
    SHORT_STAY = "short_stay"  # discharged the day of admission
    RETAKE_PHOTO = "retake_photo"  # most of the page could not be read
    UNREADABLE = "unreadable"


class Group(str, Enum):
    ASK_HOSPITAL = "ask_hospital"  # the doctor or billing desk can correct it before discharge
    MISMATCH = "mismatch"
    CANNOT_READ = "cannot_read"
    INFO = "info"  # nothing to do; shown so the family knows where they stand


@dataclass(frozen=True)
class Flag:
    kind: FlagKind
    group: Group
    page_id: str
    field: str
    evidence: str  # the text that triggered the flag
    reason: str  # one plain sentence for the family
    clause_id: str | None = None


@dataclass(frozen=True)
class PageRef:
    page_id: str
    kind: DocKind
    image: str  # path relative to the pack directory


@dataclass
class PackManifest:
    """pack.json: what a pack contains. Judges' own packs need only this, no truth."""

    pack_id: str
    pages: list[PageRef]
    policy_uin: str


@dataclass(frozen=True)
class PlantedIssue:
    kind: FlagKind
    page_id: str
    field: str


@dataclass
class PackTruth:
    """truth.json: written by the generator, read by the evaluator."""

    pack_id: str
    condition: str  # "render" or "photo"
    pages: dict[str, dict[str, str]]  # page_id -> field name -> true text
    history_lines: dict[str, list[str]]  # page_id -> true history lines
    issues: list[PlantedIssue]
    # page_id -> [[description, amount digits], ...]; default keeps older truth files loadable
    bill_lines: dict[str, list[list[str]]] = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        return not self.issues


def dump(obj, path: Path) -> None:
    path.write_text(json.dumps(asdict(obj), indent=2, ensure_ascii=False), encoding="utf-8")


def load_manifest(path: Path) -> PackManifest:
    d = json.loads(path.read_text(encoding="utf-8"))
    pages = [PageRef(p["page_id"], DocKind(p["kind"]), p["image"]) for p in d["pages"]]
    return PackManifest(d["pack_id"], pages, d["policy_uin"])


def load_truth(path: Path) -> PackTruth:
    d = json.loads(path.read_text(encoding="utf-8"))
    issues = [PlantedIssue(FlagKind(i["kind"]), i["page_id"], i["field"]) for i in d["issues"]]
    return PackTruth(
        d["pack_id"],
        d["condition"],
        d["pages"],
        d["history_lines"],
        issues,
        d.get("bill_lines", {}),
    )
