import hashlib
import json

import pytest
from PIL import Image

from daava_darpan import published, schema
from daava_darpan.schema import FlagKind


def _pages(n, size=(1240, 1754)):
    return [Image.new("RGB", size, "white") for _ in range(n)]


def test_sample_summary_pack_has_the_expected_values_and_issues(tmp_path):
    truth = published.build_sample_summary(_pages(3), tmp_path)
    pack = tmp_path / published.SAMPLE_PACK_ID
    manifest = schema.load_manifest(pack / "pack.json")
    assert [p.page_id for p in manifest.pages] == [
        "p1_discharge_summary",
        "p2_discharge_summary",
        "p3_discharge_summary",
    ]
    assert all(p.kind == schema.DocKind.DISCHARGE_SUMMARY for p in manifest.pages)
    assert all((pack / p.image).is_file() for p in manifest.pages)
    first = truth.pages["p1_discharge_summary"]
    assert first["admission_date"] == "27/10/2026" and first["discharge_date"] == "31/10/2026"
    assert first["onset"] == "2 months" and "diagnosis" not in first  # free text: read by eye
    assert truth.history_lines["p1_discharge_summary"][0].startswith("Type 2 diabetes for 6 years")
    kinds = sorted((i.kind.value, i.page_id) for i in truth.issues)
    assert kinds == [
        ("missing_signature", "p3_discharge_summary"),
        ("missing_stamp", "p1_discharge_summary"),
        ("missing_stamp", "p2_discharge_summary"),
        ("missing_stamp", "p3_discharge_summary"),
        ("ped_phrase", "p1_discharge_summary"),
    ]
    assert schema.load_truth(pack / "truth.json").issues == truth.issues


def test_sample_summary_needs_three_pages(tmp_path):
    with pytest.raises(ValueError, match="3 pages"):
        published.build_sample_summary(_pages(2), tmp_path)


def test_fetch_checks_the_pinned_hash(tmp_path):
    good = published.Source("https://example.invalid/a.pdf", hashlib.sha256(b"pdf").hexdigest())
    (tmp_path / "a.pdf").write_bytes(b"pdf")
    assert published.fetch(good, tmp_path) == tmp_path / "a.pdf"  # cached copy, no download
    (tmp_path / "a.pdf").write_bytes(b"changed")
    with pytest.raises(ValueError, match="sha256"):
        published.fetch(good, tmp_path)


def test_page_size_is_rounded_from_points():
    assert published.pixel_size((612.0, 792.0), 150) == (1275, 1650)
    assert published.pixel_size((594.96, 841.92), 150) == (1240, 1754)


def test_build_writes_both_sets(tmp_path, monkeypatch):
    calls = []

    def fake_render(pdf, pages, dpi=150):
        calls.append((pdf.name, tuple(pages)))
        size = (1275, 1650) if pdf.name == published.CARD.filename else (1240, 1754)
        return _pages(len(pages), size)

    monkeypatch.setattr(published, "fetch", lambda source, folder: folder / source.filename)
    monkeypatch.setattr(published, "render_pages", fake_render)
    summary = published.build(tmp_path / "out", tmp_path / "pdfs")
    assert calls == [
        (published.CARD.filename, (1,)),
        (published.SAMPLE_SUMMARY.filename, (4, 5, 6)),
    ]
    assert summary["real_format_packs"] == 10 and summary["sample_pages"] == 3
    assert (tmp_path / "out" / "real-format" / "rf01" / "pack.json").is_file()
    assert (tmp_path / "out" / "sample-summary" / "ds01" / "truth.json").is_file()
    manifest = json.loads((tmp_path / "out" / "sources.json").read_text())
    assert {s["sha256"] for s in manifest} == {
        published.CARD.sha256,
        published.SAMPLE_SUMMARY.sha256,
    }


def test_issue_kinds_are_known():
    for issue in published.SAMPLE_ISSUES:
        assert isinstance(issue.kind, FlagKind)


def test_fetch_names_the_client(tmp_path, monkeypatch):
    # One publisher answers 403 to Python's default user agent.
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"pdf"

    def fake_urlopen(request, timeout):
        seen["agent"] = request.get_header("User-agent")
        return Response()

    monkeypatch.setattr(published.urllib.request, "urlopen", fake_urlopen)
    source = published.Source("https://example.invalid/b.pdf", hashlib.sha256(b"pdf").hexdigest())
    published.fetch(source, tmp_path)
    assert seen["agent"].startswith("daava-darpan")
