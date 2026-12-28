"""Rules that turn page readings into flags. Each rule: (readings, policy) -> list[Flag]."""

from __future__ import annotations

from collections.abc import Callable

from ..quality import check_retake
from ..schema import Flag, PageReading, Policy
from .bill import check_bill_total, check_investigation_only, check_room_rent
from .dates import check_date_mismatch, check_initial_wait, check_short_stay
from .history import (
    check_onset_before_policy,
    check_ped_phrase,
    check_prescription_before_cover,
)
from .marks import check_missing_signature, check_missing_stamp
from .unreadable import check_unreadable

# Shown once in the report footer; no single flag repeats it.
ACCURACY_NOTE = "We only ask for records to be accurate, never for true history to be removed."

Rule = Callable[[list[PageReading], Policy], list[Flag]]

ALL_RULES: list[Rule] = [
    check_ped_phrase,
    check_onset_before_policy,
    check_prescription_before_cover,
    check_date_mismatch,
    check_initial_wait,
    check_short_stay,
    check_bill_total,
    check_room_rent,
    check_investigation_only,
    check_missing_stamp,
    check_missing_signature,
    check_unreadable,
    check_retake,
]
