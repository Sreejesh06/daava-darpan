"""Which kind of claim paper a photo is, asked of the model so a family need not tag pages."""

from pathlib import Path

import pytest

from daava_darpan.reader import KIND_PROMPT, classify_page, parse_kind_answer
from daava_darpan.schema import DocKind


@pytest.mark.parametrize(
    ("answer", "kind"),
    [
        ("Discharge summary.", DocKind.DISCHARGE_SUMMARY),
        ("This page is a hospital bill.", DocKind.BILL),
        ("Final Bill / Invoice", DocKind.BILL),
        ("prescription", DocKind.PRESCRIPTION),
        ("Other", None),
        ("A laboratory report.", None),
        ("It could be a bill or a prescription.", None),  # two answers: do not pick one
        ("", None),
    ],
)
def test_answer_names_one_kind_or_none(answer: str, kind: DocKind | None) -> None:
    assert parse_kind_answer(answer) is kind


def test_classify_asks_the_kind_question_once(tmp_path: Path) -> None:
    asked = []

    class Backend:
        def generate(self, image, prompt_id, prompt):
            asked.append((image, prompt_id, prompt))
            return "Hospital bill"

    image = tmp_path / "IMG_1.jpg"
    assert classify_page(Backend(), image) is DocKind.BILL
    assert asked == [(image, KIND_PROMPT.prompt_id, KIND_PROMPT.text)]
