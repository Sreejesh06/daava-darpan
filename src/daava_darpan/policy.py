"""Load a family's policy: schedule values plus the clauses a flag can cite."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime
from pathlib import Path

import yaml

from .schema import Clause, Policy

# Shipped inside the package so a plain `pip install` finds them.
POLICY_DIR = Path(__file__).resolve().parent / "policies"
TOPICS = ("ped", "moratorium", "room_rent", "investigation_only")
# IRDAI (Insurance Products) Regulations 2024, Sch III para 7 caps the wait for disclosed
# pre-existing diseases at 36 months; standard exclusion Excl01 allows up to 48, which older
# schedules may still carry.
MAX_PED_WAITING_MONTHS = 48

# How a family may write a declared condition on the schedule, mapped to the short name the
# history rules match. A name missing here is rejected rather than silently never matching.
CONDITION_ALIASES: dict[str, str] = {
    "htn": "htn",
    "hypertension": "htn",
    "bp": "htn",
    "high bp": "htn",
    "high blood pressure": "htn",
    "diabetes": "diabetes",
    "dm": "diabetes",
    "t2dm": "diabetes",
    "t1dm": "diabetes",
    "diabetes mellitus": "diabetes",
    "type 2 diabetes": "diabetes",
    "asthma": "asthma",
    "bronchial asthma": "asthma",
    "hypothyroidism": "hypothyroidism",
    "hypothyroid": "hypothyroidism",
    "thyroid": "hypothyroidism",
    "copd": "copd",
    "ckd": "ckd",
    "chronic kidney disease": "ckd",
    "cad": "cad",
    "ihd": "cad",
    "coronary artery disease": "cad",
    "epilepsy": "epilepsy",
    "seizure disorder": "epilepsy",
}


# A policy file may give only its schedule; then flags cite the standard clauses, without a page.
STANDARD_CLAUSES_FROM = POLICY_DIR / "SAMPLE-HEALTH-001.yaml"
ROOM_RENT_CLAUSE_ID = "Room rent"


def standard_clauses(ped_waiting_months: int) -> dict[str, Clause]:
    """Plain-words standard clauses (Excl01, moratorium, Excl04, room rent) with no page."""
    d = yaml.safe_load(STANDARD_CLAUSES_FROM.read_text(encoding="utf-8"))
    clauses = {topic: Clause(**(c | {"page": None})) for topic, c in d["clauses"].items()}
    ped = clauses["ped"]
    clauses["ped"] = replace(
        ped, text=ped.text.replace("36 months", f"{ped_waiting_months} months")
    )
    clauses["room_rent"] = replace(clauses["room_rent"], clause_id=ROOM_RENT_CLAUSE_ID)
    return clauses


def load_policy(path: Path) -> Policy:
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        raise ValueError(f"{path.name}: expected schedule values such as start_date")
    start = _schedule_date(path, "start_date", d["start_date"])
    inception = d.get("first_inception_date")
    if inception is not None and _schedule_date(path, "first_inception_date", inception) > start:
        raise ValueError(f"{path.name}: first_inception_date is after start_date")
    wait = d["ped_waiting_months"]
    if not isinstance(wait, int) or not 0 <= wait <= MAX_PED_WAITING_MONTHS:
        raise ValueError(
            f"{path.name}: ped_waiting_months must be 0 to {MAX_PED_WAITING_MONTHS}, got {wait!r}"
        )
    if "clauses" in d:
        clauses = {topic: Clause(**c) for topic, c in d["clauses"].items()}
    else:
        clauses = standard_clauses(wait)
    unknown = set(clauses) - set(TOPICS)
    if unknown:
        raise ValueError(f"{path.name}: unknown clause topics {sorted(unknown)}")
    return Policy(
        uin=d.get("uin", "your policy"),
        insurer=d["insurer"],
        product=d.get("product", "your policy"),
        start_date=d["start_date"],
        room_rent_limit_per_day=d.get("room_rent_limit_per_day"),
        ped_waiting_months=wait,
        clauses=clauses,
        first_inception_date=inception,
        declared_conditions=_declared(path, d.get("declared_conditions") or ()),
    )


def _declared(path: Path, names) -> tuple[str, ...]:
    keys: list[str] = []
    for name in names:
        written = " ".join(str(name).lower().split())
        key = CONDITION_ALIASES.get(written)
        if key is None:
            raise ValueError(
                f"{path.name}: unknown declared condition {name!r};"
                f" use one of {sorted(set(CONDITION_ALIASES.values()))}"
            )
        if key not in keys:
            keys.append(key)
    return tuple(keys)


def _schedule_date(path: Path, name: str, text: str) -> date:
    try:
        return datetime.strptime(str(text), "%d/%m/%Y").date()
    except ValueError:
        raise ValueError(f"{path.name}: {name} must be DD/MM/YYYY, got {text!r}") from None


def policy_for(uin: str, policy_dir: Path = POLICY_DIR) -> Policy:
    path = policy_dir / f"{uin}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no policy file for UIN {uin!r} in {policy_dir}")
    return load_policy(path)
