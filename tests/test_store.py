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
