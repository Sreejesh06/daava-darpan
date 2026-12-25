import json

import pytest

from daava_darpan.reader import RecordingStore


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "page.png"
    path.write_bytes(b"png")
    return path


def test_seconds_cover_only_the_records_served_in_this_run(tmp_path, image):
    path = tmp_path / "rec.jsonl"
    first = RecordingStore(path)
    for i in range(5):
        first.put(image, f"bill.json.v{i}", "p", "{}", seconds=float(i + 1))

    reloaded = RecordingStore(path)
    assert reloaded.seconds == []  # loading a file serves nothing
    assert reloaded.get(image, "bill.json.v2", "p") == "{}"
    assert reloaded.get(image, "bill.json.v2", "p") == "{}"  # served twice, timed once
    assert reloaded.get(image, "bill.json.v9", "p") is None
    assert reloaded.seconds == [3.0]
    assert reloaded.served_prompt_ids == ["bill.json.v2"]


def test_fresh_records_count_as_served(tmp_path, image):
    store = RecordingStore(tmp_path / "rec.jsonl")
    store.put(image, "bill.lines.v3", "p", "total: 5", seconds=2.5)
    store.put(image, "bill.json.v3", "p", "{}")  # untimed: served, but adds no timing
    assert store.seconds == [2.5]
    assert store.served_prompt_ids == ["bill.json.v3", "bill.lines.v3"]


def test_prompt_ids_list_everything_in_the_file(tmp_path, image):
    path = tmp_path / "rec.jsonl"
    assert RecordingStore(path).prompt_ids == frozenset()
    store = RecordingStore(path)
    store.put(image, "bill.json.v2", "p", "{}")
    store.put(image, "bill.lines.v2", "p", "")
    assert RecordingStore(path).prompt_ids == frozenset({"bill.json.v2", "bill.lines.v2"})


def test_cut_short_final_line_is_skipped_with_a_warning(tmp_path, image):
    path = tmp_path / "rec.jsonl"
    store = RecordingStore(path)
    store.put(image, "bill.json.v3", "p", "{}")
    store.put(image, "bill.lines.v3", "p", "total: 5")
    whole = path.read_bytes()
    path.write_bytes(whole + b'{"key": "abc", "prompt_id": "bill.js')

    with pytest.warns(UserWarning, match="line 3 is cut short"):
        reloaded = RecordingStore(path)
    assert reloaded.get(image, "bill.json.v3", "p") == "{}"
    assert reloaded.get(image, "bill.lines.v3", "p") == "total: 5"

    # The fragment is cut before the next write, so the file loads cleanly again.
    reloaded.put(image, "bill.json.v4", "p", "{}")
    assert path.read_bytes().startswith(whole)
    assert RecordingStore(path).prompt_ids == frozenset(
        {"bill.json.v3", "bill.lines.v3", "bill.json.v4"}
    )


def test_corrupt_line_before_the_last_one_still_raises(tmp_path, image):
    path = tmp_path / "rec.jsonl"
    store = RecordingStore(path)
    store.put(image, "bill.json.v3", "p", "{}")
    lines = path.read_text(encoding="utf-8")
    path.write_text('{"key": "abc", "prompt' + "\n" + lines, encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        RecordingStore(path)


def test_new_tokens_are_stored_when_given_and_old_records_still_load(tmp_path, image):
    path = tmp_path / "rec.jsonl"
    old = {"key": "k", "prompt_id": "bill.json.v1", "output": "{}"}
    path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    store = RecordingStore(path)
    store.put(image, "bill.json.v3", "p", "{}", seconds=1.0, new_tokens=812)
    store.put(image, "bill.lines.v3", "p", "total: 5")
    assert store.new_tokens == [812]

    reloaded = RecordingStore(path)
    assert reloaded.prompt_ids == frozenset({"bill.json.v1", "bill.json.v3", "bill.lines.v3"})
    reloaded.get(image, "bill.lines.v3", "p")
    reloaded.get(image, "bill.json.v3", "p")
    assert reloaded.new_tokens == [812]
