"""Load a family's policy: schedule values plus the clauses a flag can cite."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import yaml

from .schema import Clause, Policy

# Shipped inside the package so a plain `pip install` finds them.
POLICY_DIR = Path(__file__).resolve().parent / "policies"
TOPICS = ("ped", "room_rent", "investigation_only")


def load_policy(path: Path) -> Policy:
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    clauses = {topic: Clause(**c) for topic, c in d["clauses"].items()}
    unknown = set(clauses) - set(TOPICS)
    if unknown:
        raise ValueError(f"{path.name}: unknown clause topics {sorted(unknown)}")
    start = _schedule_date(path, "start_date", d["start_date"])
    inception = d.get("first_inception_date")
    if inception is not None and _schedule_date(path, "first_inception_date", inception) > start:
        raise ValueError(f"{path.name}: first_inception_date is after start_date")
    declared = tuple(str(c).strip().lower() for c in d.get("declared_conditions") or ())
    return Policy(
        uin=d["uin"],
        insurer=d["insurer"],
        product=d["product"],
        start_date=d["start_date"],
        room_rent_limit_per_day=d.get("room_rent_limit_per_day"),
        ped_waiting_months=d["ped_waiting_months"],
        clauses=clauses,
        first_inception_date=inception,
        declared_conditions=declared,
    )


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
