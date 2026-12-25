"""History, onset and pre-cover prescription rules: wording, cover tiers and phrase matching."""

from __future__ import annotations

import re
from datetime import date

import pytest

from daava_darpan.pipeline import check_pack
from daava_darpan.policy import POLICY_DIR, load_policy, policy_for
from daava_darpan.rules import ACCURACY_NOTE
from daava_darpan.rules.dates import add_months, check_date_mismatch, months_between
from daava_darpan.rules.history import (
    MORATORIUM_SOURCE,
    _has_ped_phrase,
    check_onset_before_policy,
    check_ped_phrase,
    check_prescription_before_cover,
    onset_start,
    parse_onset,
)
from daava_darpan.rules.unreadable import check_unreadable
from daava_darpan.schema import DocKind, Flag, FlagKind, Group, PageReading, Policy, Status, Value

SAMPLE_POLICY_PATH = POLICY_DIR / "SAMPLE-HEALTH-001.yaml"
BANNED = ("recent", "typo", "correct it", "never ask")
# The one place a doctor's correction is suggested: a written onset that may be a slip.
ALLOWED_CORRECTION = "ask the doctor to correct it in writing and sign it"
INSTRUCTION_VERBS = ("ask", "make", "tell", "check", "keep", "show", "look", "retake", "give")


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


def _summary(history: list[str] | None = None, **fields: str | Value) -> PageReading:
    return PageReading(
        page_id="s1",
        kind=DocKind.DISCHARGE_SUMMARY,
        fields={n: t if isinstance(t, Value) else _val(t) for n, t in fields.items()},
        history_lines=[_val(h) for h in history or []],
    )


def _rx(text: str) -> PageReading:
    return PageReading("rx1", DocKind.PRESCRIPTION, {"prescription_date": _val(text, "rx1")})


def _history_flags(admission: str | Value, **policy_changes) -> list[Flag]:
    """Line, onset and prescription flags for one admission under one policy."""
    policy = _policy(**policy_changes)
    summary = _summary(
        ["K/C/O hypertension for 10 yrs"], admission_date=admission, onset="since 2010"
    )
    pages = [summary, _rx("10/06/2010")]
    return (
        check_ped_phrase(pages, policy)
        + check_onset_before_policy(pages, policy)
        + check_prescription_before_cover(pages, policy)
    )


# One admission per cover tier, with cover from 01/01/2020 unless the policy says otherwise.
TIERS = {
    "under_wait": ("15/06/2022", {"start_date": "01/01/2020"}),
    "after_wait": ("15/06/2023", {"start_date": "01/01/2020"}),
    "moratorium": ("15/06/2025", {"start_date": "01/01/2020"}),
    "unknown": (_val("15/06/2022", status=Status.REVIEW), {"start_date": "01/01/2020"}),
    "unconfirmed": (
        _val("15/06/2022", status=Status.REVIEW),
        {"start_date": "01/01/2024", "first_inception_date": "01/01/2020"},
    ),
    "before_cover": ("15/06/2019", {"start_date": "01/01/2020"}),
}


@pytest.mark.parametrize("tier", TIERS)
def test_history_reasons_are_short_and_never_coach_a_change_of_true_history(tier: str) -> None:
    admission, changes = TIERS[tier]
    flags = _history_flags(admission, **changes)
    assert {f.field for f in flags} == {"history_lines", "onset", "prescription_date"}
    for flag in flags:
        lowered = flag.reason.lower()
        if flag.field == "onset":
            lowered = lowered.replace(ALLOWED_CORRECTION, "")
        for word in BANNED:
            assert word not in lowered, (flag.field, flag.reason)
        assert len(flag.reason.split()) <= 40, flag.reason
        assert len(re.findall(r"[.!?](?:\s|$)", flag.reason)) <= 3, flag.reason
        assert not re.search(r"\bPED\b", flag.reason)
        if flag.group is Group.INFO:
            sentences = re.split(r"(?<=[.!?])\s+", lowered)
            assert not any(s.startswith(INSTRUCTION_VERBS) for s in sentences), flag.reason


def test_accuracy_note_is_exported_for_the_report_footer() -> None:
    assert ACCURACY_NOTE == (
        "We only ask for records to be accurate, never for true history to be removed."
    )


def test_under_wait_reason_for_a_declared_condition_gives_the_wait_end() -> None:
    summary = _summary(["K/C/O HTN"], admission_date="15/06/2024")
    [flag] = check_ped_phrase([summary], _policy(declared_conditions=("htn",)))
    assert flag.group is Group.ASK_HOSPITAL and flag.clause_id == "Excl01"
    assert flag.reason == (
        "Your policy may not pay for care of high BP until 01/04/2027."
        " Other waiting periods in your policy may still apply."
        " Ask the doctor to note in writing whether this admission was caused by high BP."
    )


def test_under_wait_reason_for_an_undeclared_condition_gives_no_end_date() -> None:
    [flag] = check_ped_phrase([_summary(["K/C/O HTN"], admission_date="15/06/2024")], _policy())
    assert flag.group is Group.ASK_HOSPITAL and flag.clause_id == "Excl01"
    assert flag.reason == (
        "If your proposal form leaves out high BP, the insurer may reject this claim or cancel"
        " your cover. A waiting period may also apply."
        " Ask the doctor to note in writing whether this admission was caused by high BP."
    )
    assert "until" not in flag.reason and "covered" not in flag.reason


def test_ped_lines_on_one_page_merge_into_one_flag() -> None:
    lines = ["K/C/O HTN", "Fever for 3 days", "H/o bronchial asthma since 6 years"]
    [flag] = check_ped_phrase([_summary(lines, admission_date="15/06/2024")], _policy())
    assert flag.evidence == "K/C/O HTN | H/o bronchial asthma since 6 years"
    assert "these conditions" in flag.reason


def test_non_disclosure_reason_after_the_wait() -> None:
    [flag] = check_ped_phrase(
        [_summary(["K/C/O DM"], admission_date="15/06/2023")], _policy(start_date="01/01/2020")
    )
    assert flag.group is Group.MISMATCH
    assert flag.reason == (
        "If your proposal form leaves out diabetes, the insurer may reject this claim or cancel"
        " your cover. If so, tell the insurer now. If the summary is wrong, show older records"
        " with the real date."
    )


def test_pre_policy_prescription_reason_names_the_dates() -> None:
    [flag] = check_prescription_before_cover([_rx("10/06/2023")], _policy())
    assert flag.reason.startswith(
        "This prescription is dated 10/06/2023, before your continuous cover began on 01/04/2024."
    )
    assert check_date_mismatch([_rx("10/06/2023")], _policy()) == []


def test_onset_reason_quotes_the_onset_and_asks_for_a_written_fix() -> None:
    [flag] = check_onset_before_policy(
        [_summary(admission_date="15/06/2024", onset="3 years")], _policy()
    )
    assert flag.reason == (
        "Summary says this illness has been present for 3 years, before your cover began on"
        " 01/04/2024. If that is wrong, ask the doctor to correct it in writing and sign it."
        " If it is right, leave it."
    )


# --- cover tiers ---


def _ped_at(admission: str | Value, **policy_changes) -> list[Flag]:
    policy = _policy(**{"start_date": "01/01/2020", **policy_changes})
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
    assert "01/01/2023" not in flag.reason and "waiting period may also apply" in flag.reason
    # A declared condition still waits out the waiting period, to a known date.
    [declared] = _ped_at("01/12/2022", declared_conditions=("htn",))
    assert declared.group is Group.ASK_HOSPITAL
    assert "may not pay for care of high BP until 01/01/2023" in declared.reason


@pytest.mark.parametrize("admission", ["01/01/2023", "01/12/2024"])  # 36 and 59 months
def test_ped_tier_after_waiting_period_depends_on_declaration(admission: str) -> None:
    [flag] = _ped_at(admission)
    assert flag.group is Group.MISMATCH
    assert flag.reason.startswith("If your proposal form leaves out high BP")
    assert _ped_at(admission, declared_conditions=("htn",)) == []


def test_ped_tier_after_moratorium_is_information_only() -> None:
    [flag] = _ped_at("01/01/2025")  # 60 months
    assert flag.group is Group.INFO
    assert flag.clause_id == "moratorium"
    assert flag.evidence == f"K/C/O HTN | {MORATORIUM_SOURCE}"
    assert "not mentioning high BP" in flag.reason and "limits still apply" in flag.reason
    assert "unless it proves fraud" in flag.reason
    assert "sum insured you first took" in flag.reason
    assert "IRDAI" not in flag.reason and "cannot be contested" not in flag.reason


def test_moratorium_is_checked_before_the_wait() -> None:
    [flag] = _ped_at("01/01/2025", ped_waiting_months=72)  # a wait past 60 cannot win
    assert flag.group is Group.INFO


def test_admission_before_cover_is_a_date_problem_not_a_wait() -> None:
    [flag] = check_ped_phrase([_summary(["K/C/O HTN"], admission_date="20/12/2023")], _policy())
    assert flag.group is Group.MISMATCH and flag.clause_id is None
    assert flag.reason == (
        "The admission date 20/12/2023 is before your cover began on 01/04/2024."
        " Check the dates on the summary and the policy."
    )
    assert "wait" not in flag.reason and "-" not in flag.reason


def test_first_inception_date_counts_ported_cover() -> None:
    policy = _policy(start_date="01/04/2024", first_inception_date="01/04/2017")
    summary = _summary(["K/C/O HTN"], admission_date="15/06/2024")
    [flag] = check_ped_phrase([summary], policy)
    assert flag.group is Group.INFO


def _uncertain_admission(history: list[str]) -> PageReading:
    return _summary(history, admission_date=_val("01/01/2025", status=Status.REVIEW))


def test_uncertain_admission_uses_the_cover_already_held_at_policy_start() -> None:
    [info] = check_ped_phrase(
        [_uncertain_admission(["K/C/O HTN"])], policy_for("SAMPLE-HEALTH-002")
    )
    assert info.group is Group.INFO
    declared = policy_for("SAMPLE-HEALTH-003")
    assert check_ped_phrase([_uncertain_admission(["K/C/O HTN"])], declared) == []
    [undeclared] = check_ped_phrase([_uncertain_admission(["K/C/O DM"])], declared)
    assert undeclared.reason.startswith("Admission date unclear, but if your proposal form")
    [unknown] = check_ped_phrase(
        [_uncertain_admission(["K/C/O HTN"])], policy_for("SAMPLE-HEALTH-001")
    )
    assert unknown.group is Group.ASK_HOSPITAL
    assert "may apply" in unknown.reason and "could not be checked" in unknown.reason


def test_prescription_before_cover_follows_the_cover_tiers() -> None:
    def flag_at(admission: str, **changes) -> Flag:
        pages = [_rx("01/06/2014"), _summary(admission_date=admission)]
        [flag] = check_prescription_before_cover(pages, _policy(**changes))
        assert flag.kind is FlagKind.ONSET_BEFORE_POLICY and flag.field == "prescription_date"
        return flag

    ported = flag_at("01/10/2024", first_inception_date="01/01/2015")  # 117 months
    assert ported.group is Group.INFO and ported.clause_id == "moratorium"
    short = flag_at("01/12/2025")  # 20 months
    assert short.group is Group.ASK_HOSPITAL and short.clause_id == "Excl01"
    assert "ending 01/04/2027 only if the illness is on your proposal form" in short.reason


def test_declaration_must_cover_every_condition_in_the_line() -> None:
    policy = _policy(start_date="01/01/2020", declared_conditions=("htn",))
    both = _summary(["K/C/O HTN and T2DM"], admission_date="01/01/2023")
    assert len(check_ped_phrase([both], policy)) == 1
    hypertension = _summary(["Known case of hypertension"], admission_date="01/01/2023")
    assert check_ped_phrase([hypertension], policy) == []


@pytest.mark.parametrize(
    ("line", "declared"),
    [
        ("K/C/O HTN and migraine", False),
        ("K/C/O gout, HTN", False),
        ("K/C/O HTN", True),
        ("K/C/O essential hypertension", True),
    ],
)
def test_an_illness_outside_the_dictionary_is_not_declared(line: str, declared: bool) -> None:
    policy = policy_for("SAMPLE-HEALTH-003")  # htn declared, cover since 01/04/2021
    flags = check_ped_phrase([_summary([line], admission_date="01/08/2024")], policy)  # 40 months
    assert (flags == []) is declared, flags


def _yaml_policy(tmp_path, extra: str, wait: str = "36"):
    text = SAMPLE_POLICY_PATH.read_text(encoding="utf-8")
    text = text.replace("ped_waiting_months: 36", f"ped_waiting_months: {wait}")
    path = tmp_path / "P.yaml"
    path.write_text(text.replace("start_date: 01/04/2024", "start_date: 01/04/2021") + extra)
    return load_policy(path)


@pytest.mark.parametrize(
    ("declared", "line"),
    [
        ("hypertension", "K/C/O hypertension for 5 yrs"),
        ("ckd", "K/C/O chronic kidney disease"),
        ("dm", "K/C/O T2DM"),
        ("DM", "K/C/O DM2"),
        ("thyroid", "K/C/O hypothyroidism on thyroxine"),
        ("High Blood Pressure", "K/C/O HTN"),
    ],
)
def test_declared_conditions_in_ordinary_words(tmp_path, declared: str, line: str) -> None:
    policy = _yaml_policy(tmp_path, f"declared_conditions: [{declared}]\n")
    summary = _summary([line], admission_date="01/08/2024")  # 40 months
    assert check_ped_phrase([summary], policy) == []


def test_unknown_declared_condition_and_bad_wait_are_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="unknown declared condition"):
        _yaml_policy(tmp_path, "declared_conditions: [foo]\n")
    with pytest.raises(ValueError, match="ped_waiting_months"):
        _yaml_policy(tmp_path, "", wait="72")
    with pytest.raises(ValueError, match="ped_waiting_months"):
        _yaml_policy(tmp_path, "", wait="49")
    with pytest.raises(ValueError, match="ped_waiting_months"):
        _yaml_policy(tmp_path, "", wait="-1")
    assert _yaml_policy(tmp_path, "", wait="0").ped_waiting_months == 0
    # Older schedules may carry the 48-month wait that standard exclusion Excl01 allows.
    assert _yaml_policy(tmp_path, "", wait="48").ped_waiting_months == 48


def test_shipped_policies_quote_the_investigation_exclusion() -> None:
    for uin in ("SAMPLE-HEALTH-001", "SAMPLE-HEALTH-002", "SAMPLE-HEALTH-003"):
        policy = policy_for(uin)
        assert policy.clauses["investigation_only"].text == (
            "Expenses related to any admission primarily for diagnostics and evaluation"
            " purposes only are excluded."
        )
        assert "first policy" in policy.clauses["moratorium"].text


def test_shipped_policies_cite_a_moratorium_clause() -> None:
    for uin in ("SAMPLE-HEALTH-001", "SAMPLE-HEALTH-002", "SAMPLE-HEALTH-003"):
        policy = policy_for(uin)
        assert policy.clauses["moratorium"].clause_id == "moratorium"
        assert "(d)" in policy.clauses["ped"].text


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


# --- when a condition began ---


@pytest.mark.parametrize(
    ("line", "flagged"),
    [
        ("K/C/O DM since 2025", False),
        ("H/O HTN for 6 months", False),
        ("K/C/O DM since 2019", True),
        ("K/C/O HTN for 5 yrs", True),
        ("K/C/O DM, admitted with fever for 3 days", True),  # the 3 days are about the fever
    ],
)
def test_condition_that_began_during_cover_is_not_pre_existing(line: str, flagged: bool) -> None:
    summary = _summary([line], admission_date="01/06/2025")
    assert bool(check_ped_phrase([summary], _policy())) is flagged


def test_condition_that_may_have_begun_either_side_of_cover_start_asks_for_records() -> None:
    [flag] = check_ped_phrase(
        [_summary(["K/C/O DM since 2024"], admission_date="01/06/2025")], _policy()
    )
    assert (flag.kind, flag.group) == (FlagKind.UNREADABLE, Group.CANNOT_READ)
    assert flag.reason == (
        "We could not tell if diabetes began before your cover started on 01/04/2024."
        " Check older records for when it began."
    )


@pytest.mark.parametrize(
    ("onset", "flagged"), [("since 2021", False), ("since 2020", True), ("since Mar 2021", True)]
)
def test_onset_flags_only_when_its_latest_date_is_before_cover(onset: str, flagged: bool) -> None:
    summary = _summary(admission_date="01/06/2025", onset=onset)
    policy = _policy(start_date="01/04/2021")
    assert bool(check_onset_before_policy([summary], policy)) is flagged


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
        "Not a k/c/o asthma",
        "no k/c/o",
        "No known comorbidities",
        "Admitted 2 years after last visit",
        "Chronic smoker, 20 pack-years",
        "No history of diabetes for 5 years",
        "Father k/c/o HTN",
        "Mother - DM",
        "Family h/o DM",
        "FH: HTN",
        "Father k/c/o HTN for 10 yrs",
        "Mother - DM x 15 years",
        "Family history: DM for 10 years, HTN since 2015",
        "F/H/O DM since 20 yrs",
        "Family h/o DM for 5 years",
    ],
)
def test_ped_phrase_false_positives(line_text: str) -> None:
    assert check_ped_phrase([_summary([line_text], admission_date="15/06/2024")], _policy()) == []


@pytest.mark.parametrize(
    "line_text",
    [
        "DM for 1.5 yrs",
        "Diabetes - 4 years",
        "HTN since 2019",
        "Seizure disorder 6 yrs",
        "Chronic kidney disease stage 3",
        "No significant past history except k/c/o DM since 5 yrs",
        "Nil other comorbidities apart from k/c/o HTN",
        "No alcohol or smoking k/c/o DM",
        "UHID No 4521 k/c/o HTN",
        "Father k/c/o HTN, k/c/o DM since 5 yrs",
        "Family history of DM. K/C/O HTN for 5 yrs",
        "Mother of two, k/c/o HTN",
        "Mother of two k/c/o HTN",
    ],
)
def test_ped_phrase_found_in_context(line_text: str) -> None:
    assert _has_ped_phrase(line_text)
    summary = _summary([line_text], admission_date="15/06/2024")
    assert len(check_ped_phrase([summary], _policy())) == 1


# --- onset ---


@pytest.mark.parametrize(
    ("text", "start", "end"),
    [
        ("3 years", date(2021, 6, 15), date(2021, 6, 15)),
        ("1.5 yrs", date(2022, 12, 15), date(2022, 12, 15)),
        ("2 weeks", date(2024, 6, 1), date(2024, 6, 1)),
        ("2-3 years", date(2021, 6, 15), date(2021, 6, 15)),
        ("4 to 6 months", date(2023, 12, 15), date(2023, 12, 15)),
        ("yesterday", date(2024, 6, 14), date(2024, 6, 14)),
        ("since morning", date(2024, 6, 15), date(2024, 6, 15)),
        ("today", date(2024, 6, 15), date(2024, 6, 15)),
        ("few days", date(2024, 6, 8), date(2024, 6, 8)),
        ("since 2019", date(2019, 1, 1), date(2019, 12, 31)),
        ("since Feb 2024", date(2024, 2, 1), date(2024, 2, 29)),
        ("since 15/03/2019", date(2019, 3, 15), date(2019, 3, 15)),
    ],
)
def test_parse_onset_gives_a_date_span(text: str, start: date, end: date) -> None:
    onset = parse_onset(text)
    assert onset is not None
    admission = date(2024, 6, 15)
    assert (onset.start(admission), onset.end(admission)) == (start, end)


def test_onset_start_needs_an_admission_for_durations() -> None:
    assert onset_start("3 years", None) is None
    assert onset_start("since 15/03/2019", None) == date(2019, 3, 15)
    assert onset_start("unknown", date(2024, 6, 15)) is None
    assert parse_onset("-3 years") is None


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
    assert flag.reason.startswith("Summary says this illness began before your cover.")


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


def test_whole_pack_keeps_one_card_per_kind_on_a_summary() -> None:
    lines = ["K/C/O HTN", "K/C/O DM for 8 years", "H/o asthma since 2010"]
    flags = check_pack([_summary(lines, admission_date="15/06/2024", onset="3 years")], _policy())
    assert sorted(f.kind for f in flags) == [FlagKind.ONSET_BEFORE_POLICY, FlagKind.PED_PHRASE]


def test_schedule_only_policy_gets_the_standard_clauses_without_pages(tmp_path):
    path = tmp_path / "mine.yaml"
    path.write_text(
        "insurer: My Insurer\nstart_date: 01/04/2023\nroom_rent_limit_per_day: 4000\n"
        "ped_waiting_months: 24\ndeclared_conditions: [High BP]\n",
        encoding="utf-8",
    )
    policy = load_policy(path)
    assert policy.uin == "your policy" and policy.insurer == "My Insurer"
    assert policy.declared_conditions == ("htn",)
    assert set(policy.clauses) == {"ped", "moratorium", "room_rent", "investigation_only"}
    assert all(c.page is None for c in policy.clauses.values())
    assert "24 months" in policy.clauses["ped"].text
    assert policy.clauses["investigation_only"].clause_id == "Excl04"
