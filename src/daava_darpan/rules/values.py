"""Access to read values for rules: only values both reads agree on may drive a flag."""

from __future__ import annotations

from ..schema import Status, Value


def certain(val: Value | None) -> str | None:
    """The value's text when it is ACCEPTed; None for REVIEW, ABSTAIN or a missing value."""
    if val is None or val.status is not Status.ACCEPT or val.text is None:
        return None
    return val.text
