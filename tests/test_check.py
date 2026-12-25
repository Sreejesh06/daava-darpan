"""Photos in, report out: the command a family (or a tester) runs on their own pages."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image
from test_end_to_end import _write_oracle_recordings

from daava_darpan import check, report
from daava_darpan.pipeline import photo_pages
from daava_darpan.policy import POLICY_DIR
from daava_darpan.reader import RecordingStore, ReplayBackend
from daava_darpan.schema import DocKind, load_manifest


@pytest.fixture
def family(tmp_path: Path):
    """A synthetic pack with a room-rent issue on its bill, copied out as loose photos."""
    packs = tmp_path / "packs"
    check_dir = tmp_path / "family"
    check_dir.mkdir()
    # generate() is seeded: pack_002 of this run has two pages and a room-rent issue on the bill.
    from daava_darpan.synth import generate

    generate(packs, n=4, seed=4)
    store = RecordingStore(tmp_path / "rec.jsonl")
    _write_oracle_recordings(packs, store)
    pack = packs / "pack_002"
    manifest = load_manifest(pack / "pack.json")
    # New names in a new folder: replay must find the recordings by image content alone.
    photos = []
    for i, page in enumerate(manifest.pages, 1):
        photo = check_dir / f"IMG_{i:04d}.png"
        shutil.copy(pack / page.image, photo)
        photos.append(photo)
    kinds = ",".join(p.kind.value for p in manifest.pages)
    return {
        "pack": pack,
        "manifest": manifest,
        "photos": photos,
        "kinds": kinds,
        "recordings": store.path,
        "policy": manifest.policy_uin,
        "out": tmp_path / "report.html",
    }


def _args(f, **over) -> list[str]:
    opts = {
        "--photos": [str(p) for p in f["photos"]],
        "--kinds": f["kinds"],
        "--policy": f["policy"],
        "--recordings": str(f["recordings"]),
        "--out": str(f["out"]),
    } | over
    argv: list[str] = []
    for key, value in opts.items():
        if value is None:
            continue
        argv.append(key)
        argv.extend(value if isinstance(value, list) else [value])
    return argv


def test_replay_writes_the_same_report_as_the_pack_command(family, tmp_path):
    assert check.main(_args(family)) == 0
    html = family["out"].read_text(encoding="utf-8")

    assert html.startswith("<!DOCTYPE html>")
    assert "Ask the hospital before you leave" in html
    assert "Bill, page 2" in html
    assert "2 pages checked" in html

    from_pack = tmp_path / "from_pack.html"
    argv = ["--pack", str(family["pack"]), "--recordings", str(family["recordings"])]
    assert report.main([*argv, "--out", str(from_pack)]) == 0
    assert html == from_pack.read_text(encoding="utf-8")


def test_summary_line_counts_in_words(family, capsys):
    assert check.main(_args(family)) == 0
    out = capsys.readouterr().out
    assert ": 2 pages, 1 flag." in out, out


def test_policy_can_be_a_yaml_path_and_kind_a_short_name(family):
    path = POLICY_DIR / f"{family['policy']}.yaml"
    kinds = family["kinds"].replace("discharge_summary", "summary").upper()
    assert check.main(_args(family, **{"--policy": str(path), "--kinds": kinds})) == 0
    assert "Bill, page 2" in family["out"].read_text(encoding="utf-8")


def test_pages_are_numbered_in_photo_order():
    pages = photo_pages([Path("b.jpg"), Path("a.jpg")], [DocKind.BILL, DocKind.PRESCRIPTION])
    assert [(p.page_id, p.kind, p.image) for p in pages] == [
        ("p1", DocKind.BILL, "b.jpg"),
        ("p2", DocKind.PRESCRIPTION, "a.jpg"),
    ]


def test_live_records_outputs_that_replay_gives_back(family, tmp_path, monkeypatch):
    oracle = ReplayBackend(RecordingStore(family["recordings"]))

    class FakePatram:
        def __init__(self, quant: str = "nf4") -> None:
            self.quant = quant

        def generate(self, image, prompt_id, prompt):
            return oracle.generate(image, prompt_id, prompt)

    monkeypatch.setattr("daava_darpan.reader.PatramBackend", FakePatram)
    recorded = tmp_path / "live.jsonl"
    live_out = tmp_path / "live.html"
    argv = _args(family, **{"--recordings": str(recorded), "--out": str(live_out)})
    assert check.main([*argv, "--live", "--quant", "int8"]) == 0
    assert recorded.is_file() and '"tag": "patram-int8"' in recorded.read_text(encoding="utf-8")

    monkeypatch.setattr("daava_darpan.reader.PatramBackend", None)
    assert check.main(_args(family, **{"--recordings": str(recorded)})) == 0
    assert family["out"].read_text(encoding="utf-8") == live_out.read_text(encoding="utf-8")


def test_single_read_replays_the_same_recordings(family):
    assert check.main([*_args(family), "--reads", "a"]) == 0
    assert family["out"].is_file()


def _fails(argv, capsys, *needles: str) -> None:
    assert check.main(argv) == 1
    err = capsys.readouterr().err
    for needle in needles:
        assert needle in err, err


def test_kind_count_must_match_photo_count(family, capsys):
    _fails(_args(family, **{"--kinds": "bill"}), capsys, "2 photos but 1 kind")


def test_unknown_kind_is_named(family, capsys):
    _fails(_args(family, **{"--kinds": "summary,invoice"}), capsys, "'invoice'", "bill")


def test_missing_photo_is_named(family, capsys, tmp_path):
    missing = tmp_path / "nope.jpg"
    photos = [str(family["photos"][0]), str(missing)]
    _fails(_args(family, **{"--photos": photos}), capsys, str(missing))


def test_live_needs_a_recordings_path(family, capsys):
    _fails([*_args(family, **{"--recordings": None}), "--live"], capsys, "--live", "--recordings")


def test_replay_needs_a_recordings_file(family, capsys, tmp_path):
    _fails(_args(family, **{"--recordings": None}), capsys, "--recordings")
    gone = tmp_path / "gone.jsonl"
    _fails(_args(family, **{"--recordings": str(gone)}), capsys, str(gone))


def test_unknown_policy_lists_the_shipped_ones(family, capsys):
    _fails(_args(family, **{"--policy": "NO-SUCH"}), capsys, "NO-SUCH", "SAMPLE-HEALTH-001")


def test_replay_miss_names_the_photo(family, capsys, tmp_path):
    fresh = tmp_path / "fresh.png"
    Image.new("RGB", (40, 40), "white").save(fresh)
    photos = [str(family["photos"][0]), str(fresh)]
    _fails(_args(family, **{"--photos": photos}), capsys, "Replay miss", str(fresh))
    assert not family["out"].exists()


def test_module_import_does_not_load_torch():
    code = "import sys, daava_darpan.check; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def _record_kinds(f, answers: list[str]) -> None:
    from daava_darpan.reader import KIND_PROMPT

    store = RecordingStore(f["recordings"])
    for photo, answer in zip(f["photos"], answers, strict=True):
        store.put(photo, KIND_PROMPT.prompt_id, KIND_PROMPT.text, answer)


_ANSWERS = {
    "discharge_summary": "Discharge summary",
    "bill": "Hospital bill",
    "prescription": "Prescription",
}


def test_without_kinds_patram_names_each_page_and_the_report_is_the_same(family, tmp_path):
    assert check.main(_args(family)) == 0
    tagged = family["out"].read_text(encoding="utf-8")

    _record_kinds(family, [_ANSWERS[k] for k in family["kinds"].split(",")])
    auto_out = tmp_path / "auto.html"
    assert check.main(_args(family, **{"--kinds": None, "--out": str(auto_out)})) == 0
    assert auto_out.read_text(encoding="utf-8") == tagged


def test_a_page_that_is_not_a_claim_paper_is_named_and_left_out(family, capsys):
    answers = [_ANSWERS[k] for k in family["kinds"].split(",")]
    answers[0] = "Other"
    _record_kinds(family, answers)
    assert check.main(_args(family, **{"--kinds": None})) == 0
    html = family["out"].read_text(encoding="utf-8")
    assert "Not checked" in html and "IMG_0001.png" in html
    assert f"{len(answers) - 1} pages checked" in html or "1 page checked" in html
    assert "IMG_0001.png: not a discharge summary, bill or prescription" in capsys.readouterr().out


def test_no_claim_paper_among_the_photos_stops(family, capsys):
    _record_kinds(family, ["Other"] * len(family["photos"]))
    _fails(_args(family, **{"--kinds": None}), capsys, "none of the photos")
