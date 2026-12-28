import pytest

from daava_darpan.reader import RecordingBackend, RecordingStore
from daava_darpan.reader.backends import device_map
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
    assert reloaded.get(image, "a", "p") == "{}"
    assert len(reloaded.seconds) == 1 and reloaded.seconds[0] >= 0


def test_store_refuses_outputs_from_another_model_setup(tmp_path):
    image = tmp_path / "page.png"
    image.write_bytes(b"png")
    path = tmp_path / "rec.jsonl"
    RecordingStore(path, tag="patram-nf4").put(image, "a", "p", "{}")

    with pytest.raises(ValueError, match="separate recordings file"):
        RecordingStore(path, tag="patram-int8")
    assert RecordingStore(path).get(image, "a", "p") == "{}"  # replay reads any tag


def test_single_read_runs_and_model_load_time():
    summary = speed_summary([10.0, 20.0], calls_per_page=1, model_load_seconds=95.4)
    assert summary["seconds_per_page"] == 15.0
    assert summary["model_load_seconds"] == 95.4
    table = format_speed(summary)
    assert "| Model load (seconds) | 95.4 |" in table
    assert "one read" in table
    assert "Model load" not in format_speed(speed_summary([10.0]))
    with pytest.raises(ValueError):
        speed_summary([1.0], calls_per_page=0)


def test_quantised_weights_stay_on_one_gpu():
    assert device_map("nf4", cuda=True) == {"": 0}
    assert device_map("int8", cuda=True) == {"": 0}
    assert device_map("fp16", cuda=True) == "auto"  # 16 GB of weights spread over two T4s
    assert device_map("nf4", cuda=False) == "auto"


def test_uneven_calls_per_page_scale_the_page_time_and_name_the_calls() -> None:
    summary = speed_summary([12.0, 12.0, 6.0], calls_per_page=2.5)
    assert summary["seconds_per_page"] == 25.0
    assert "Seconds per page (2.5 calls a page) | 25.0" in format_speed(summary)


def test_model_facts_report_weights_and_peak_memory_in_gib() -> None:
    from daava_darpan.speed import format_model_facts, model_facts

    facts = model_facts(
        "int8",
        load_seconds=81.24,
        weight_bytes=8_589_934_592,
        peak_bytes=[6_442_450_944, 4_294_967_296],
    )
    assert facts == {
        "quant": "int8",
        "load_seconds": 81.2,
        "weight_gib": 8.0,
        "peak_gib": 10.0,
        "gpus": 2,
    }
    table = format_model_facts(facts)
    assert "| Weights in GPU memory (GiB) | 8.0 |" in table
    assert "| Peak GPU memory, all GPUs (GiB) | 10.0 |" in table


def test_model_facts_count_only_gpus_that_held_memory() -> None:
    from daava_darpan.speed import model_facts

    facts = model_facts("int8", load_seconds=1.0, weight_bytes=1, peak_bytes=[2**30, 0])
    assert facts["gpus"] == 1
