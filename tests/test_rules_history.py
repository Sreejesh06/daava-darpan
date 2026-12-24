"""History, onset and pre-policy prescription rules: wording, cover tiers and phrase matching."""

from __future__ import annotations

from pathlib import Path

from daava_darpan.policy import load_policy
from daava_darpan.rules.dates import check_date_mismatch
from daava_darpan.rules.history import check_onset_before_policy, check_ped_phrase
from daava_darpan.schema import DocKind, Flag, PageReading, Policy, Status, Value

SAMPLE_POLICY_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "policies" / "SAMPLE-HEALTH-001.yaml"
)
NEVER_REMOVE = "Never ask for true history to be removed."
BANNED = ("recent", "typo", "correct it")


def _policy(**changes) -> Policy:
    base = load_policy(SAMPLE_POLICY_PATH)
    fields = {
        "uin": base.uin,
        "insurer": base.insurer,
        "product": base.product,
        "start_date": base.start_date,
        "room_rent_limit_per_day": base.room_rent_limit_per_day,
        "ped_waiting_months": base.ped_waiting_months,
        "clauses": base.clauses,
    }
    fields.update(changes)
    return Policy(**fields)


def _val(text: str | None, page_id: str = "s1", status: Status = Status.ACCEPT) -> Value:
    return Value(text=text, status=status, page_id=page_id)


def _summary(history: list[str] | None = None, **fields: str) -> PageReading:
    return PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={name: _val(text) for name, text in fields.items()},
        history_lines=[_val(h) for h in history or []],
    )


def _history_flags(policy: Policy | None = None) -> list[Flag]:
    policy = policy or _policy()
    summary = _summary(
        ["K/C/O hypertension for 5 yrs"],
        admission_date="15/06/2024",
        onset="3 years",
    )
    rx = PageReading(
        page_id="rx1",
        kind=DocKind.PRESCRIPTION,
        fields={"prescription_date": _val("10/06/2023", "rx1")},
    )
    flags = check_ped_phrase([summary], policy) + check_onset_before_policy([summary], policy)
    flags += [f for f in check_date_mismatch([rx], policy) if f.field == "prescription_date"]
    return flags


def test_history_reasons_never_coach_a_change_of_true_history() -> None:
    flags = _history_flags()
    assert {f.field for f in flags} == {"history_lines", "onset", "prescription_date"}
    for flag in flags:
        lowered = flag.reason.lower()
        for word in BANNED:
            assert word not in lowered, (flag.field, flag.reason)
        assert flag.reason.endswith(NEVER_REMOVE)


def test_ped_reason_gives_both_branches() -> None:
    [flag] = check_ped_phrase([_summary(["K/C/O HTN"], admission_date="15/06/2024")], _policy())
    reason = flag.reason.lower()
    assert "if it is true, do not change it" in reason
    assert "declared" in reason
    assert "related to this admission" in reason
    assert "if it is wrong" in reason and "in writing" in reason and "real date" in reason


def test_pre_policy_prescription_reason_names_the_date() -> None:
    rx = PageReading(
        page_id="rx1",
        kind=DocKind.PRESCRIPTION,
        fields={"prescription_date": _val("10/06/2023", "rx1")},
    )
    [flag] = check_date_mismatch([rx], _policy())
    assert flag.reason.startswith(
        "This prescription is dated 10/06/2023, before your policy began."
        " Keep your proposal form ready if you declared this condition."
    )


def test_onset_reason_asks_for_accuracy() -> None:
    [flag] = check_onset_before_policy(
        [_summary(admission_date="15/06/2024", onset="3 years")], _policy()
    )
    assert "accurate" in flag.reason.lower()
