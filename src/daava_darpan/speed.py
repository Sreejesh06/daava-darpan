"""Throughput and cost from the per-call timings stored with live recordings."""

from __future__ import annotations

import statistics

CALLS_PER_PAGE = 2  # two independent reads a page; pages with a signature add a third, shorter call


def _percentile(sorted_values: list[float], q: float) -> float:
    # shortcut: nearest-rank percentile; enough for a few hundred calls, use numpy for more
    index = max(0, min(len(sorted_values) - 1, round(q * len(sorted_values)) - 1))
    return sorted_values[index]


def speed_summary(
    seconds: list[float],
    usd_per_gpu_hour: float | None = None,
    calls_per_page: float = CALLS_PER_PAGE,
    model_load_seconds: float | None = None,
) -> dict | None:
    """Latency per model call, pages per minute and (given a GPU price) cost per 1000 pages."""
    if not seconds:
        return None
    if any(s < 0 for s in seconds):
        raise ValueError("call timings must be non-negative")
    if calls_per_page <= 0:
        raise ValueError(f"calls_per_page must be > 0, got {calls_per_page}")
    ordered = sorted(seconds)
    per_call = statistics.fmean(ordered)
    per_page = per_call * calls_per_page
    summary = {
        "calls": len(ordered),
        "calls_per_page": calls_per_page,
        "seconds_per_call_mean": round(per_call, 2),
        "seconds_per_call_p50": round(statistics.median(ordered), 2),
        "seconds_per_call_p95": round(_percentile(ordered, 0.95), 2),
        "seconds_per_page": round(per_page, 2),
        "pages_per_minute": round(60 / per_page, 2) if per_page else None,
        "usd_per_gpu_hour": usd_per_gpu_hour,
        "usd_per_1000_pages": None,
    }
    if usd_per_gpu_hour is not None:
        summary["usd_per_1000_pages"] = round(per_page * 1000 / 3600 * usd_per_gpu_hour, 2)
    if model_load_seconds is not None:
        summary["model_load_seconds"] = model_load_seconds
    return summary


def format_speed(summary: dict) -> str:
    """Markdown table rows for a speed summary."""
    cost = summary["usd_per_1000_pages"]
    calls = summary.get("calls_per_page", CALLS_PER_PAGE)
    reads = {1: "one read", 2: "two reads"}.get(calls, f"{calls:g} calls a page")
    rows = [
        ("Model calls timed", summary["calls"]),
        ("Seconds per call (mean / p50 / p95)", "{} / {} / {}".format(
            summary["seconds_per_call_mean"],
            summary["seconds_per_call_p50"],
            summary["seconds_per_call_p95"],
        )),
        (f"Seconds per page ({reads})", summary["seconds_per_page"]),
        ("Pages per minute", summary["pages_per_minute"]),
        (
            "USD per 1000 pages",
            f"{cost} at {summary['usd_per_gpu_hour']} USD/GPU-hour" if cost is not None else "n/a",
        ),
    ]  # fmt: skip
    if summary.get("model_load_seconds") is not None:
        rows.append(("Model load (seconds)", summary["model_load_seconds"]))
    lines = ["", "| Speed | Value |", "|---|---|"]
    lines += [f"| {name} | {value} |" for name, value in rows]
    return "\n".join(lines) + "\n"


GIB = 2**30


def model_facts(quant: str, load_seconds: float, weight_bytes: int, peak_bytes: list[int]) -> dict:
    """What a quantisation setting costs in memory: weights, peak use summed over GPUs."""
    return {
        "quant": quant,
        "load_seconds": round(load_seconds, 1),
        "weight_gib": round(weight_bytes / GIB, 2),
        "peak_gib": round(sum(peak_bytes) / GIB, 2),
        "gpus": sum(1 for used in peak_bytes if used > 0),
    }


def format_model_facts(facts: dict) -> str:
    """Markdown table rows for model_facts."""
    rows = [
        ("Weights", facts["quant"]),
        ("GPUs used", facts["gpus"]),
        ("Model load (seconds)", facts["load_seconds"]),
        ("Weights in GPU memory (GiB)", facts["weight_gib"]),
        ("Peak GPU memory, all GPUs (GiB)", facts["peak_gib"]),
    ]
    lines = ["", "| Model | Value |", "|---|---|"]
    lines += [f"| {name} | {value} |" for name, value in rows]
    return "\n".join(lines) + "\n"
