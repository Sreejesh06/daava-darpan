import base64
import io
import json
import threading
import urllib.error
import urllib.request

import pytest
from PIL import Image

from daava_darpan.web.app import Checker, SampleLibrary, WebInputError, doc_kinds, featured
from daava_darpan.web.server import serve


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    lib = SampleLibrary(tmp_path_factory.mktemp("samples"), count=4, seed=7)
    lib.ensure()
    return lib


@pytest.fixture(scope="module")
def base_url(samples):
    server = serve(Checker(samples), "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _get(url):
    try:
        with urllib.request.urlopen(url) as res:
            return res.status, res.headers, res.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers, err.read()


def _post(url, body: bytes):
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as res:
            return res.status, res.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def _png() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_featured_covers_every_planted_kind_and_adds_a_clean_family():
    listing = [
        {"id": "a", "planted": ["ped_phrase", "missing_stamp"]},
        {"id": "b", "planted": ["ped_phrase"]},
        {"id": "c", "planted": ["room_rent_over_limit"]},
        {"id": "d", "planted": []},
    ]
    picked = featured(listing)
    assert picked == ["a", "c", "d"]


def test_featured_skips_photo_copies():
    listing = [
        {"id": "a_photo", "planted": ["ped_phrase"], "photo_copy": True},
        {"id": "a", "planted": ["ped_phrase"], "photo_copy": False},
        {"id": "c_photo", "planted": [], "photo_copy": True},
        {"id": "c", "planted": [], "photo_copy": False},
    ]
    assert featured(listing) == ["a", "c"]


def test_photo_copies_are_marked(tmp_path):
    lib = SampleLibrary(tmp_path, count=2, seed=7)
    from daava_darpan.synth import generate

    generate(tmp_path, n=2, seed=7, simulated_photo=True)
    listing = lib.listing()
    assert [s["photo_copy"] for s in listing] == [False, True, False, True]
    assert listing[1]["id"] == listing[0]["id"] + "_photo"


def test_doc_kinds_lists_the_three_papers_in_order():
    assert [k["value"] for k in doc_kinds()] == ["summary", "bill", "prescription"]


def test_listing_shows_pages_and_planted_issues(samples):
    listing = samples.listing()
    assert len(listing) == 4
    first = listing[0]
    assert first["patient"] and first["pages"][0]["image"].startswith("/samples/")
    assert isinstance(first["planted"], list)


def test_sample_check_without_recordings_says_it_used_the_answer_key(samples):
    result = Checker(samples).check_sample("pack_001")
    assert result["mode"] == "answer_key"
    assert "answer key" in result["mode_note"]
    assert [s["group"] for s in result["sections"]] == [
        "ask_hospital",
        "mismatch",
        "cannot_read",
        "info",
    ]
    assert result["statuses"]["review"] == result["statuses"]["abstain"] == 0
    for section in result["sections"]:
        for flag in section["flags"]:
            assert flag["reason"] and flag["page_label"]


def test_unknown_or_escaping_sample_ids_are_refused(samples):
    checker = Checker(samples)
    for bad in ("pack_999", "../pack_001", "", "/etc"):
        with pytest.raises(WebInputError):
            checker.check_sample(bad)


def test_photos_need_a_gpu_or_recordings(samples):
    with pytest.raises(WebInputError, match="GPU"):
        Checker(samples).check_photos([{"kind": "summary", "data": _png()}], "SAMPLE-HEALTH-001")


def test_photo_input_is_validated_before_reading(samples, tmp_path):
    rec = tmp_path / "rec.jsonl"
    rec.write_text("", encoding="utf-8")
    checker = Checker(samples, recordings=rec)
    cases = [
        ([], "at least one"),
        ([{"kind": "xray", "data": _png()}], "summary, bill or prescription"),
        ([{"kind": "bill", "data": "not base64!"}], "did not arrive whole"),
        ([{"kind": "bill", "data": base64.b64encode(b"GIF89a....").decode()}], "JPEG or PNG"),
        ([{"kind": "bill", "data": _png()}] * 13, "at most 12"),
    ]
    for photos, message in cases:
        with pytest.raises(WebInputError, match=message):
            checker.check_photos(photos, "SAMPLE-HEALTH-001")
    # Valid input that was never recorded says so instead of guessing.
    with pytest.raises(WebInputError, match="never read on a GPU"):
        checker.check_photos([{"kind": "bill", "data": _png()}], "SAMPLE-HEALTH-001")


def test_pages_and_static_files_are_served(base_url):
    for path in ("/", "/check", "/how", "/sources", "/static/css/site.css", "/static/js/check.js"):
        status, headers, body = _get(base_url + path)
        assert status == 200, path
        assert body
    status, headers, _ = _get(base_url + "/")
    assert headers["X-Content-Type-Options"] == "nosniff"


def test_api_returns_samples_policies_and_a_check(base_url):
    status, _, body = _get(base_url + "/api/samples")
    data = json.loads(body)
    assert status == 200 and len(data["samples"]) == 4 and data["featured"]
    status, _, body = _get(base_url + "/api/policies")
    assert status == 200 and json.loads(body)["policies"]
    status, _, body = _get(base_url + "/api/check?sample=pack_002")
    assert status == 200 and json.loads(body)["sample"] == "pack_002"
    status, headers, body = _get(base_url + "/api/report?sample=pack_002")
    assert status == 200 and b"Claim paper check" in body
    status, _, body = _get(base_url + "/api/status")
    assert json.loads(body) == {"reader": "answer_key", "photos": False}


def test_answer_keys_and_files_outside_the_roots_are_not_served(base_url):
    for path in (
        "/samples/pack_001/truth.json",
        "/samples/pack_001/pack.json",
        "/samples/../../etc/passwd",
        "/static/../app.py",
        "/static/%2e%2e/server.py",
        "/nowhere",
    ):
        status, _, _ = _get(base_url + path)
        assert status == 404, path


def test_bad_requests_get_a_sentence_not_a_traceback(base_url):
    status, _, body = _get(base_url + "/api/check?sample=pack_999")
    assert status == 400 and "no sample family" in json.loads(body)["error"]
    status, body = _post(base_url + "/api/check", b"{not json")
    assert status == 400 and json.loads(body)["error"]
    status, body = _post(base_url + "/api/check", json.dumps({"photos": "x"}).encode())
    assert status == 400
    status, body = _post(
        base_url + "/api/check",
        json.dumps(
            {"policy": "SAMPLE-HEALTH-001", "photos": [{"kind": "bill", "data": _png()}]}
        ).encode(),
    )
    assert status == 400 and "GPU" in json.loads(body)["error"]
