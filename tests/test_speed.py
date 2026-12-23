import pytest

from daava_darpan.reader import RecordingBackend, RecordingStore
from daava_darpan.speed import format_speed, speed_summary


def test_speed_summary_turns_call_timings_into_throughput_and_cost():
    summary = speed_summary([10.0, 20.0, 30.0, 40.0], usd_per_gpu_hour=0.36)

    assert summary["seconds_per_call_mean"] == 25.0
    assert summary["seconds_per_page"] == 50.0  # two reads per page
    assert summary["pages_per_minute"] == 1.2
    assert summary["usd_per_1000_pages"] == 5.0  # 50 s * 1000 / 3600 h * 0.36
    assert "5.0 at 0.36" in format_speed(summary)


def test_speed_summary_without_timings_or_price():
    assert speed_summary([]) is None
    assert speed_summary([12.0])["usd_per_1000_pages"] is None
    with pytest.raises(ValueError):
        speed_summary([-1.0])


def test_recording_backend_stores_call_seconds(tmp_path):
    class Inner:
        def generate(self, image, prompt_id, prompt):
            return "{}"

    image = tmp_path / "page.png"
    image.write_bytes(b"png")
    path = tmp_path / "rec.jsonl"
    RecordingBackend(Inner(), RecordingStore(path, tag="patram-nf4")).generate(image, "a", "p")

    reloaded = RecordingStore(path, tag="patram-nf4")
    assert len(reloaded.seconds) == 1 and reloaded.seconds[0] >= 0


def test_store_refuses_outputs_from_another_model_setup(tmp_path):
    image = tmp_path / "page.png"
    image.write_bytes(b"png")
    path = tmp_path / "rec.jsonl"
    RecordingStore(path, tag="patram-nf4").put(image, "a", "p", "{}")

    with pytest.raises(ValueError, match="separate recordings file"):
        RecordingStore(path, tag="patram-int8")
    assert RecordingStore(path).get(image, "a", "p") == "{}"  # replay reads any tag
