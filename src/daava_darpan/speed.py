"""Throughput and cost from the per-call timings stored with live recordings."""

from __future__ import annotations

import statistics

CALLS_PER_PAGE = 2  # every page is read twice with independent prompts


def _percentile(sorted_values: list[float], q: float) -> float:
    # shortcut: nearest-rank percentile; enough for a few hundred calls, use numpy for more
    index = max(0, min(len(sorted_values) - 1, round(q * len(sorted_values)) - 1))
    return sorted_values[index]


def speed_summary(seconds: list[float], usd_per_gpu_hour: float | None = None) -> dict | None:
    """Latency per model call, pages per minute and (given a GPU price) cost per 1000 pages."""
    if not seconds:
        return None
    if any(s < 0 for s in seconds):
        raise ValueError("call timings must be non-negative")
    ordered = sorted(seconds)
    per_call = statistics.fmean(ordered)
    per_page = per_call * CALLS_PER_PAGE
    summary = {
        "calls": len(ordered),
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
    return summary


def format_speed(summary: dict) -> str:
    """Markdown table rows for a speed summary."""
    cost = summary["usd_per_1000_pages"]
    rows = [
        ("Model calls timed", summary["calls"]),
        ("Seconds per call (mean / p50 / p95)", "{} / {} / {}".format(
            summary["seconds_per_call_mean"],
            summary["seconds_per_call_p50"],
            summary["seconds_per_call_p95"],
        )),
        ("Seconds per page (two reads)", summary["seconds_per_page"]),
        ("Pages per minute", summary["pages_per_minute"]),
        (
            "USD per 1000 pages",
            f"{cost} at {summary['usd_per_gpu_hour']} USD/GPU-hour" if cost is not None else "n/a",
        ),
    ]  # fmt: skip
    lines = ["", "| Speed | Value |", "|---|---|"]
    lines += [f"| {name} | {value} |" for name, value in rows]
    return "\n".join(lines) + "\n"
