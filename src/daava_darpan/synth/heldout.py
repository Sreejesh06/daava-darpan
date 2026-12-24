"""Held-out wording: the same facts as the standard packs, phrased in ways no rule test uses.

Scores on these packs measure how the rules handle wording they were not written against.
Do not tune the rules to these strings; add new ones here instead.
"""

from __future__ import annotations

from .content import Wording

HELDOUT = Wording(
    clean_history_sets=(
        ["No comorbidities.", "No drug allergy known."],
        ["Not a known diabetic or hypertensive.", "No previous surgery."],
        ["No significant illness in the past.", "Teetotaller, no tobacco use."],
        ["Past history: nil relevant.", "Allergies: none known."],
        ["Patient denies any long-term illness.", "Not on any regular medicines."],
        ["No past admissions.", "Family history not significant."],
    ),
    clean_onsets=(
        "x 4 days",
        "1 wk",
        "since 5 days",
        "since last 6 days",
        "8 days back",
        "x 9 days",
    ),
    # Undated or begun 6+ years before admission, as in the standard set.
    ped_phrases=(
        "Diabetic for the past 9 years, on insulin",
        "Asthmatic since childhood, uses an inhaler",
        "Old case of hypothyroidism, on thyroxine 50 mcg",
        "Known epileptic on Tab. Levetiracetam since 2016",
        "Chronic kidney disease stage 3, under nephrology follow-up",
    ),
    htn_phrases=("Hypertensive x 10 yrs, on Tab. Telmisartan", "Known hypertensive since 2015"),
    declared_htn_line="Known hypertensive, on Tab. Telmisartan 40 mg OD.",
    chronic_diagnoses=(
        "Diabetic Ketoacidosis",
        "Hypertensive Emergency with Headache",
        "Infective Exacerbation of Chronic Bronchitis",
        "Rheumatoid Arthritis Flare",
    ),
    old_onsets=("since 2018", "x 7 yrs", "x 5 years", "since March 2020"),
)
