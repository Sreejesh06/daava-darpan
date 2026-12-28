import json
from pathlib import Path

from daava_darpan.web.real import STATIC_REAL, outcome, pick


def _row(a, b, kept, truth="10.00"):
    return {
        "dataset": "cord",
        "truth": {"total": truth},
        "read": {"read A": {"total": a}, "read B": {"total": b}, "two reads": {"total": kept}},
    }


def test_outcomes_name_each_case():
    assert outcome(_row("10.00", "10.00", "10.00")) == "agree_right"
    assert outcome(_row("12.00", "12.00", "12.00")) == "agree_wrong"
    assert outcome(_row("10.00", "12.00", None)) == "disagree"
    assert outcome(_row(None, None, None)) == "none"


def test_pick_takes_the_first_of_each_outcome_in_file_order():
    rows = [_row("1", "1", "1"), _row("10.00", "10.00", "10.00"), _row("10.00", "2", None)]
    assert pick(rows, {"agree_right": 1, "disagree": 1}) == [rows[1], rows[2]]


def test_shipped_page_data_points_at_shipped_images_with_credits():
    data = json.loads((STATIC_REAL / "real.json").read_text())
    assert data["items"]
    for item in data["items"]:
        assert (STATIC_REAL / Path(item["image"]).name).is_file()
        assert "CC BY 4.0" in item["credit"]
