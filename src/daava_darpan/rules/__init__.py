"""Rules that turn page readings into flags. Each rule: (readings, policy) -> list[Flag]."""

from __future__ import annotations

from collections.abc import Callable

from ..schema import Flag, PageReading, Policy
from .bill import check_bill_total, check_investigation_only, check_room_rent
from .dates import check_date_mismatch
from .history import check_onset_before_policy, check_ped_phrase
from .marks import check_missing_signature, check_missing_stamp
from .unreadable import check_unreadable

Rule = Callable[[list[PageReading], Policy], list[Flag]]

ALL_RULES: list[Rule] = [
    check_ped_phrase,
    check_onset_before_policy,
    check_date_mismatch,
    check_bill_total,
    check_room_rent,
    check_investigation_only,
    check_missing_stamp,
    check_missing_signature,
    check_unreadable,
]
