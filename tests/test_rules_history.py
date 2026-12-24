"""History, onset and pre-policy prescription rules: wording, cover tiers and phrase matching."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from daava_darpan.policy import load_policy
from daava_darpan.rules.dates import add_months, check_date_mismatch, months_between
from daava_darpan.rules.history import check_onset_before_policy, check_ped_phrase, onset_start
from daava_darpan.rules.unreadable import check_unreadable
from daava_darpan.schema import DocKind, Flag, FlagKind, Group, PageReading, Policy, Status, Value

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


# --- cover tiers ---


def _ped_at(admission: str, **policy_changes) -> list[Flag]:
    policy = _policy(start_date="01/01/2020", **policy_changes)
    return check_ped_phrase([_summary(["K/C/O HTN"], admission_date=admission)], policy)


def test_months_between_counts_calendar_months() -> None:
    assert months_between(date(2020, 1, 1), date(2022, 12, 1)) == 35
    assert months_between(date(2020, 1, 1), date(2022, 12, 31)) == 35
    assert months_between(date(2020, 1, 1), date(2023, 1, 1)) == 36
    assert months_between(date(2021, 1, 31), date(2021, 2, 28)) == 1
    assert months_between(date(2021, 1, 31), date(2021, 2, 27)) == 0
    assert add_months(date(2024, 3, 31), -1) == date(2024, 2, 29)


def test_ped_tier_inside_waiting_period() -> None:
    [flag] = _ped_at("01/12/2022")  # 35 months
    assert flag.kind is FlagKind.PED_PHRASE and flag.group is Group.ASK_HOSPITAL
    assert flag.reason.startswith("PED waiting period may apply")
    # A declared condition still waits out the waiting period.
    [declared] = _ped_at("01/12/2022", declared_conditions=("htn",))
    assert declared.reason.startswith("PED waiting period may apply")


@pytest.mark.parametrize("admission", ["01/01/2023", "01/12/2024"])  # 36 and 59 months
def test_ped_tier_after_waiting_period_depends_on_declaration(admission: str) -> None:
    [flag] = _ped_at(admission)
    assert flag.group is Group.ASK_HOSPITAL
    assert flag.reason.lower().startswith("non-disclosure risk: check your proposal form")
    assert _ped_at(admission, declared_conditions=("htn",)) == []


def test_ped_tier_after_moratorium_is_information_only() -> None:
    [flag] = _ped_at("01/01/2025")  # 60 months
    assert flag.group is Group.INFO
    assert "established fraud" in flag.reason
    assert "29 May 2024" in flag.reason
    assert flag.reason.endswith(NEVER_REMOVE)


def test_first_inception_date_counts_ported_cover() -> None:
    policy = _policy(start_date="01/04/2024", first_inception_date="01/04/2017")
    summary = _summary(["K/C/O HTN"], admission_date="15/06/2024")
    [flag] = check_ped_phrase([summary], policy)
    assert flag.group is Group.INFO


def test_ped_tier_when_admission_date_is_uncertain() -> None:
    summary = PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={"admission_date": _val("01/01/2025", status=Status.REVIEW)},
        history_lines=[_val("K/C/O HTN")],
    )
    [flag] = check_ped_phrase([summary], _policy(start_date="01/01/2020"))
    assert flag.reason.startswith("PED waiting period may apply")
    assert "could not be checked" in flag.reason


def test_declaration_must_cover_every_condition_in_the_line() -> None:
    policy = _policy(start_date="01/01/2020", declared_conditions=("htn",))
    both = _summary(["K/C/O HTN and T2DM"], admission_date="01/01/2023")
    assert len(check_ped_phrase([both], policy)) == 1
    hypertension = _summary(["Known case of hypertension"], admission_date="01/01/2023")
    assert check_ped_phrase([hypertension], policy) == []


def test_load_policy_reads_cover_fields_and_stays_backward_compatible(tmp_path) -> None:
    base = load_policy(SAMPLE_POLICY_PATH)
    assert base.first_inception_date is None and base.declared_conditions == ()
    text = SAMPLE_POLICY_PATH.read_text(encoding="utf-8")
    extra = 'first_inception_date: "01/04/2017"\ndeclared_conditions: [HTN, " Diabetes "]\n'
    path = tmp_path / "P.yaml"
    path.write_text(text + extra, encoding="utf-8")
    loaded = load_policy(path)
    assert loaded.first_inception_date == "01/04/2017"
    assert loaded.declared_conditions == ("htn", "diabetes")
    path.write_text(text + 'first_inception_date: "01/04/2025"\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_policy(path)  # continuous cover cannot begin after the current policy


# --- phrase matching ---


@pytest.mark.parametrize(
    "line_text",
    [
        "Patient is a 62 years male",
        "Patient is a 58 years male",
        "Age 58 yrs",
        "58 yrs/M with fever",
        "N/K/C/O DM/HTN",
        "not a k/c/o HTN",
        "Patient not a k/c/o HTN",
        "no k/c/o",
        "No known comorbidities",
        "Admitted 2 years after last visit",
    ],
)
def test_ped_phrase_false_positives(line_text: str) -> None:
    assert check_ped_phrase([_summary([line_text], admission_date="15/06/2024")], _policy()) == []


@pytest.mark.parametrize(
    "line_text",
    ["DM for 1.5 yrs", "Diabetes - 4 years", "HTN since 2019", "Seizure disorder 6 yrs"],
)
def test_ped_phrase_duration_with_disease_context(line_text: str) -> None:
    summary = _summary([line_text], admission_date="15/06/2024")
    assert len(check_ped_phrase([summary], _policy())) == 1


# --- onset ---


def test_onset_parses_decimals_and_absolute_since() -> None:
    admission = date(2024, 6, 15)
    assert onset_start("DM for 1.5 yrs", admission) == date(2022, 12, 15)
    assert onset_start("3 years", admission) == date(2021, 6, 15)
    assert onset_start("2 weeks", admission) == date(2024, 6, 1)
    assert onset_start("since 2019", admission) == date(2019, 1, 1)
    assert onset_start("since March 2019", admission) == date(2019, 3, 1)
    assert onset_start("since 15/03/2019", None) == date(2019, 3, 15)
    assert onset_start("3 years", None) is None
    assert onset_start("unknown", admission) is None


def test_onset_decimal_years_no_longer_read_as_whole_years() -> None:
    summary = _summary(admission_date="15/06/2024", onset="DM for 1.5 yrs")
    assert check_onset_before_policy([summary], _policy(start_date="01/01/2022")) == []
    assert len(check_onset_before_policy([summary], _policy(start_date="01/01/2023"))) == 1


def test_onset_tier_uses_declared_diagnosis() -> None:
    policy = _policy(start_date="01/01/2020", declared_conditions=("htn",))
    page = _summary(admission_date="01/01/2023", onset="5 years", diagnosis="Hypertensive crisis")
    assert check_onset_before_policy([page], policy) == []
    page = _summary(admission_date="01/01/2023", onset="5 years", diagnosis="Pneumonia")
    [flag] = check_onset_before_policy([page], policy)
    assert flag.reason.lower().startswith("non-disclosure risk")


@pytest.mark.parametrize("onset", ["since childhood", "a long time", "-3 years"])
def test_unparseable_accepted_onset_asks_for_a_check(onset: str) -> None:
    page = _summary(admission_date="15/06/2024", onset=onset)
    assert check_onset_before_policy([page], _policy()) == []
    [flag] = check_unreadable([page], _policy())
    assert flag.kind is FlagKind.UNREADABLE and flag.group is Group.CANNOT_READ
    assert flag.field == "onset" and flag.evidence == onset
    assert (
        check_unreadable([_summary(admission_date="15/06/2024", onset="4 days")], _policy()) == []
    )
