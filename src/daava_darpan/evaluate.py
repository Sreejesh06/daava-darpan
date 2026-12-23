"""Evaluate pipeline readings and flags against synthetic pack ground truth."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import pipeline, policy, schema
from .normalize import normalize_amount, normalize_date

if TYPE_CHECKING:
    from .reader.backends import MissingRecording

SCALAR_FIELDS: frozenset[str] = frozenset(
    name for names in schema.FIELDS.values() for name in names
)

_YES_TOKENS = frozenset({"yes", "y", "true", "present", "signed", "stamped"})
_NO_TOKENS = frozenset(
    {
        "no",
        "n",
        "false",
        "absent",
        "missing",
        "unsigned",
        "not present",
        "not signed",
        "not stamped",
    }
)

_METRIC_KEYS = (
    "field_accuracy",
    "coverage",
    "wrong_among_accepted",
    "review_share",
    "abstain_share",
    "issue_recall",
    "flag_precision",
    "false_flag_pack_rate",
    "cannot_read_rate",
)


def normalise(text: str) -> str:
    """Normalise dates, rupee amounts, yes/no answers, whitespace and case."""
    cleaned = " ".join(text.strip().split()).casefold()
    if not cleaned:
        return ""
    token = cleaned.rstrip(".,!")
    if token in _YES_TOKENS:
        return "yes"
    if token in _NO_TOKENS:
        return "no"
    parsed_date = normalize_date(text)
    if parsed_date is not None:
        return parsed_date
    parsed_amount = normalize_amount(text)
    if parsed_amount is not None:
        return parsed_amount
    return cleaned


@dataclass
class _PackStats:
    pack_id: str
    condition: str
    clean: bool
    n_fields: int = 0
    n_correct: int = 0
    n_accept: int = 0
    n_wrong_accept: int = 0
    n_review: int = 0
    n_abstain: int = 0
    n_issues: int = 0
    n_issues_matched: int = 0
    n_flags: int = 0
    n_flags_matched: int = 0
    per_kind_total: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    per_kind_matched: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    false_flag: bool = False
    cannot_read: bool = False


def _issue_matched(issue: schema.PlantedIssue, flags: list[schema.Flag]) -> bool:
    require_field = issue.field in SCALAR_FIELDS
    return any(
        f.kind == issue.kind
        and f.page_id == issue.page_id
        and (not require_field or f.field == issue.field)
        for f in flags
    )


def _score_pack(
    pack_dir: Path,
    reader: pipeline.Reader,
    policy_dir: Path | None,
    policies: dict[str, schema.Policy],
) -> _PackStats:
    manifest = schema.load_manifest(pack_dir / "pack.json")
    truth = schema.load_truth(pack_dir / "truth.json")
    if manifest.pack_id != truth.pack_id:
        raise ValueError(
            f"{pack_dir.name}: pack_id mismatch ({manifest.pack_id!r} vs {truth.pack_id!r})"
        )

    pol = policies.get(manifest.policy_uin)
    if pol is None:
        pol = (
            policy.policy_for(manifest.policy_uin)
            if policy_dir is None
            else policy.policy_for(manifest.policy_uin, policy_dir)
        )
        policies[manifest.policy_uin] = pol

    readings = pipeline.read_pack(pack_dir, manifest, reader)
    flags = pipeline.check_pack(readings, pol)
    by_page = {r.page_id: r for r in readings}

    stats = _PackStats(pack_id=truth.pack_id, condition=truth.condition, clean=truth.clean)
    for page_id, truth_fields in truth.pages.items():
        reading = by_page.get(page_id)
        for field_name, truth_text in truth_fields.items():
            stats.n_fields += 1
            val = reading.fields.get(field_name) if reading is not None else None
            matched = (
                val is not None
                and val.text is not None
                and normalise(val.text) == normalise(truth_text)
            )
            if matched:
                stats.n_correct += 1
            if val is None or val.status == schema.Status.ABSTAIN:
                stats.n_abstain += 1
            elif val.status == schema.Status.REVIEW:
                stats.n_review += 1
            elif val.status == schema.Status.ACCEPT:
                stats.n_accept += 1
                if not matched:
                    stats.n_wrong_accept += 1

    for issue in truth.issues:
        kind = issue.kind.value
        stats.n_issues += 1
        stats.per_kind_total[kind] += 1
        if _issue_matched(issue, flags):
            stats.n_issues_matched += 1
            stats.per_kind_matched[kind] += 1

    actionable_flags = [f for f in flags if f.group != schema.Group.CANNOT_READ]
    planted_keys = {(i.kind, i.page_id) for i in truth.issues}
    stats.n_flags = len(actionable_flags)
    stats.n_flags_matched = sum(1 for f in actionable_flags if (f.kind, f.page_id) in planted_keys)

    if truth.clean:
        stats.false_flag = bool(actionable_flags)
        stats.cannot_read = any(f.group == schema.Group.CANNOT_READ for f in flags)

    return stats


def _percentile(sorted_vals: list[float], q: float) -> float:
    pos = (len(sorted_vals) - 1) * q
    lo_idx = int(pos)
    hi_idx = min(lo_idx + 1, len(sorted_vals) - 1)
    frac = pos - lo_idx
    return sorted_vals[lo_idx] * (1.0 - frac) + sorted_vals[hi_idx] * frac


def _bootstrap_rate(
    pairs: list[tuple[int, int]],
    resamples: list[list[int]],
) -> dict[str, float | int | None]:
    total_num = sum(num for num, _ in pairs)
    total_den = sum(den for _, den in pairs)
    if total_den == 0:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    value = total_num / total_den

    boot_vals: list[float] = []
    for idxs in resamples:
        s_den = sum(pairs[i][1] for i in idxs)
        if s_den > 0:
            s_num = sum(pairs[i][0] for i in idxs)
            boot_vals.append(s_num / s_den)

    if not boot_vals:
        lo = hi = value
    else:
        boot_vals.sort()
        lo = _percentile(boot_vals, 0.025)
        hi = _percentile(boot_vals, 0.975)
    return {"value": value, "lo": lo, "hi": hi, "n": total_den}


def _summarise(stats: list[_PackStats], n_boot: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    n_packs = len(stats)
    # Resample by base pack id so paired render and _photo packs stay together in each draw.
    groups_by_base: dict[str, list[int]] = defaultdict(list)
    for idx, s in enumerate(stats):
        groups_by_base[s.pack_id.removesuffix("_photo")].append(idx)
    clusters = list(groups_by_base.values())
    n_clusters = len(clusters)
    resamples = [
        [idx for _ in range(n_clusters) for idx in clusters[rng.randrange(n_clusters)]]
        for _ in range(n_boot)
    ]

    planted_kinds = sorted({k for s in stats for k in s.per_kind_total})
    per_kind_recall = {
        kind: _bootstrap_rate(
            [(s.per_kind_matched.get(kind, 0), s.per_kind_total.get(kind, 0)) for s in stats],
            resamples,
        )
        for kind in planted_kinds
    }

    return {
        "n_packs": n_packs,
        "n_clean_packs": sum(1 for s in stats if s.clean),
        "field_accuracy": _bootstrap_rate([(s.n_correct, s.n_fields) for s in stats], resamples),
        "coverage": _bootstrap_rate([(s.n_accept, s.n_fields) for s in stats], resamples),
        "wrong_among_accepted": _bootstrap_rate(
            [(s.n_wrong_accept, s.n_accept) for s in stats], resamples
        ),
        "review_share": _bootstrap_rate([(s.n_review, s.n_fields) for s in stats], resamples),
        "abstain_share": _bootstrap_rate([(s.n_abstain, s.n_fields) for s in stats], resamples),
        "issue_recall": _bootstrap_rate(
            [(s.n_issues_matched, s.n_issues) for s in stats], resamples
        ),
        "flag_precision": _bootstrap_rate(
            [(s.n_flags_matched, s.n_flags) for s in stats], resamples
        ),
        "false_flag_pack_rate": _bootstrap_rate(
            [(int(s.false_flag), 1) if s.clean else (0, 0) for s in stats], resamples
        ),
        "cannot_read_rate": _bootstrap_rate(
            [(int(s.cannot_read), 1) if s.clean else (0, 0) for s in stats], resamples
        ),
        "per_kind_recall": per_kind_recall,
    }


def evaluate(
    packs_dir: Path,
    reader: pipeline.Reader,
    policy_dir: Path | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Score the pipeline on all packs with truth.json under packs_dir."""
    packs_dir = Path(packs_dir)
    if not packs_dir.is_dir():
        raise FileNotFoundError(f"packs directory not found: {packs_dir}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")

    pack_dirs = sorted(
        p
        for p in packs_dir.iterdir()
        if p.is_dir() and (p / "pack.json").is_file() and (p / "truth.json").is_file()
    )
    if not pack_dirs:
        raise ValueError(f"no packs with pack.json and truth.json found in {packs_dir}")

    policies: dict[str, schema.Policy] = {}
    all_stats = [_score_pack(pack_dir, reader, policy_dir, policies) for pack_dir in pack_dirs]

    by_cond_stats: dict[str, list[_PackStats]] = defaultdict(list)
    for s in all_stats:
        by_cond_stats[s.condition].append(s)

    return {
        "n_packs": len(all_stats),
        "n_boot": n_boot,
        "seed": seed,
        "overall": _summarise(all_stats, n_boot=n_boot, seed=seed),
        "by_condition": {
            cond: _summarise(by_cond_stats[cond], n_boot=n_boot, seed=seed)
            for cond in sorted(by_cond_stats)
        },
    }


def _fmt_rate(rate: dict[str, Any] | None) -> str:
    if rate is None or rate["value"] is None:
        return "- (n=0)"
    val = rate["value"] * 100
    lo = rate["lo"] * 100
    hi = rate["hi"] * 100
    return f"{val:.1f}% [{lo:.1f}%, {hi:.1f}%] (n={rate['n']})"


def format_markdown(metrics: dict[str, Any]) -> str:
    """Format evaluation metrics into a compact Markdown table with 95% CIs."""
    conditions = list(metrics["by_condition"].keys())
    slices = [("overall", metrics["overall"])] + [
        (cond, metrics["by_condition"][cond]) for cond in conditions
    ]

    headers = ["Metric"] + [f"{name} (n={block['n_packs']} packs)" for name, block in slices]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for key in _METRIC_KEYS:
        cells = [key] + [_fmt_rate(block[key]) for _, block in slices]
        lines.append("| " + " | ".join(cells) + " |")

    for kind in metrics["overall"]["per_kind_recall"]:
        cells = [f"recall: {kind}"] + [
            _fmt_rate(block["per_kind_recall"].get(kind)) for _, block in slices
        ]
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def _format_replay_miss(exc: MissingRecording) -> str:
    return (
        f"Replay miss: no recorded output for image={exc.image!s}, "
        f"prompt_id={exc.prompt_id!s}. Run with --live to record it."
    )


def main(argv: list[str] | None = None) -> int:
    """Run evaluation from recorded or live Patram outputs and write JSON + Markdown."""
    parser = argparse.ArgumentParser(description="Evaluate Daava-Darpan on synthetic packs.")
    parser.add_argument("--packs", type=Path, default=Path("data/packs"))
    parser.add_argument("--recordings", type=Path, default=Path("recordings/patram.jsonl"))
    parser.add_argument("--live", action="store_true", help="Run Patram live and record outputs.")
    parser.add_argument(
        "--quant", choices=("nf4", "int8", "fp16"), default="nf4", help="Weights for --live."
    )
    parser.add_argument(
        "--gpu-usd-per-hour", type=float, default=None, help="GPU price, for cost per 1000 pages."
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    # Imported lazily so evaluate() and tests work without reader/torch installed.
    from daava_darpan.reader import (
        GatedReader,
        MissingRecording,
        PatramBackend,
        RecordingBackend,
        RecordingStore,
        ReplayBackend,
    )
    from daava_darpan.speed import format_speed, speed_summary

    store = RecordingStore(args.recordings, tag=f"patram-{args.quant}" if args.live else None)
    backend = (
        RecordingBackend(PatramBackend(quant=args.quant), store)
        if args.live
        else ReplayBackend(store)
    )
    reader = GatedReader(backend)

    try:
        metrics = evaluate(args.packs, reader)
    except MissingRecording as exc:
        print(_format_replay_miss(exc), file=sys.stderr)
        return 1

    speed = speed_summary(store.seconds, args.gpu_usd_per_hour)
    if speed is not None:
        metrics["speed"] = speed
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    table = format_markdown(metrics) + (format_speed(speed) if speed is not None else "")
    (args.out / "metrics.md").write_text(table, encoding="utf-8")
    print(table, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
