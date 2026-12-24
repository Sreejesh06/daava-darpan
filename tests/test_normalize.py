"""Tests for shared yes/no, date and amount normalisation."""

from __future__ import annotations

import pytest

from daava_darpan.normalize import normalize_yesno


@pytest.mark.parametrize(
    "raw",
    [
        "no",
        "No.",
        "absent",
        "Not present",
        "missing",
        "false",
        "not signed",
        "Unsigned",
        "not stamped",
        "No stamp",
        "without stamp",
        "no signature",
        "No, absent",
        "Not visible on the page",
        "Absent at the bottom",
    ],
)
def test_normalize_yesno_no(raw: str) -> None:
    assert normalize_yesno(raw) == "no"


@pytest.mark.parametrize(
    "raw",
    [
        "yes",
        "YES.",
        " Present ",
        "true",
        "available",
        "Signed",
        "stamped",
        "Yes, present",
        "Yes, a round stamp is present",
        "Present at bottom right",
        "Signed by the treating doctor",
        "Stamped in blue ink",
    ],
)
def test_normalize_yesno_yes(raw: str) -> None:
    assert normalize_yesno(raw) == "yes"


@pytest.mark.parametrize("raw", ["", "maybe", "Dr. A. Sample", "45000", "nothing", "notary"])
def test_normalize_yesno_unknown(raw: str) -> None:
    assert normalize_yesno(raw) is None
