"""Evaluate pipeline readings and flags against synthetic pack ground truth."""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import pipeline, policy, schema
from .normalize import YESNO_FIELDS, normalize_amount, normalize_date, normalize_yesno
from .reader.prompts import all_prompts_for

if TYPE_CHECKING:
    from .reader.backends import MissingRecording

SCALAR_FIELDS: frozenset[str] = frozenset(
    name for names in schema.FIELDS.values() for name in names
)

_METRIC_KEYS = (
    "coverage",
    "accepted_accuracy",
    "system_accuracy",
    "wrong_among_accepted",
    "review_share",
    "abstain_share",
    "history_line_recall",
    "bill_line_recall",
    "issue_recall",
    "flag_precision",
    "false_flag_pack_rate",
    "cannot_read_rate",
)
_Z95 = 1.959963984540054  # two-sided 95% normal quantile


class PromptVersionMismatch(ValueError):
    """The recordings were made with prompts this code no longer sends."""


def normalise(text: str, field_name: str | None = None) -> str:
    """Normalise dates, rupee amounts, whitespace and case, and yes/no answers for yes/no fields."""
    cleaned = " ".join(text.strip().split()).casefold()
    if not cleaned:
        return ""
    if field_name in YESNO_FIELDS:
        answer = normalize_yesno(text)
        if answer is not None:
            return answer
    parsed_date = normalize_date(text)
    if parsed_date is not None:
        return parsed_date
    parsed_amount = normalize_amount(text)
    if parsed_amount is not None:
        return parsed_amount
    return cleaned


def _line_text(text: str) -> str:
    return " ".join(text.split()).casefold()


@dataclass
class _PackStats:
    pack_id: str
    condition: str
    clean: bool
    n_fields: int = 0
    n_accept: int = 0
    n_wrong_accept: int = 0
    n_review: int = 0
    n_abstain: int = 0
    n_history: int = 0
    n_history_matched: int = 0
    n_bill_lines: int = 0
    n_bill_lines_matched: int = 0
    n_issues: int = 0
    n_issues_matched: int = 0
    n_flags: int = 0
    n_flags_matched: int = 0
    per_kind_total: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    per_kind_matched: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    per_field_total: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    per_field_accept: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    per_field_wrong: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    false_flag: bool = False
    cannot_read: bool = False


def _flag_hits(issue: schema.PlantedIssue, flag: schema.Flag) -> bool:
    """Same kind and page; the same field too when the issue is on a scalar field."""
    return (
        flag.kind == issue.kind
        and flag.page_id == issue.page_id
        and (issue.field not in SCALAR_FIELDS or flag.field == issue.field)
    )


def _issue_matched(issue: schema.PlantedIssue, flags: list[schema.Flag]) -> bool:
    # An INFO note tells the family nothing needs doing, so it never counts as catching an issue.
    return any(f.group != schema.Group.INFO and _flag_hits(issue, f) for f in flags)


def _without_label(line: str) -> str | None:
    """The text after a printed form label ("past history, if any: nil" -> "nil"), or None."""
    label, sep, rest = line.partition(": ")
    return rest.strip() if sep and label and rest.strip() else None


def _count_matches(truth_lines: list[str], read_lines: list[str], allow_label: bool = False) -> int:
    """How many true lines a read line equals, each read line used at most once.

    With allow_label, a read line also equals a true line when it is that line after the
    form's printed label and a colon, as a reader copies a filled form row.
    """
    remaining = list(read_lines)
    matched = 0
    for line in truth_lines:
        hit = next((r for r in remaining if r == line), None)
        if hit is None and allow_label:
            hit = next((r for r in remaining if _without_label(r) == line), None)
        if hit is not None:
            remaining.remove(hit)
            matched += 1
    return matched


def _score_lines(stats: _PackStats, truth: schema.PackTruth, reading: schema.PageReading) -> None:
    accept = schema.Status.ACCEPT
    true_history = [_line_text(t) for t in truth.history_lines.get(reading.page_id, [])]
    read_history = [
        _line_text(v.text) for v in reading.history_lines if v.status == accept and v.text
    ]
    stats.n_history += len(true_history)
    stats.n_history_matched += _count_matches(true_history, read_history, allow_label=True)

    true_bill = [
        f"{_line_text(desc)}|{normalise(amount)}"
        for desc, amount in truth.bill_lines.get(reading.page_id, [])
    ]
    read_bill = [
        f"{_line_text(line.description)}|{normalise(line.amount.text)}"
        for line in reading.bill_lines
        if line.description_status == accept
        and line.amount.status == accept
        and line.amount.text is not None
    ]
    stats.n_bill_lines += len(true_bill)
    stats.n_bill_lines_matched += _count_matches(true_bill, read_bill)


class OracleReader:
    """Reads each page as its pack's answer key says, every value accepted.

    Running the rules on these readings gives the ceiling a perfect reader could reach.
    """

    def __init__(self) -> None:
        self._truths: dict[Path, schema.PackTruth] = {}

    def read(self, image: Path, kind: schema.DocKind, page_id: str) -> schema.PageReading:
        pack_dir = Path(image).parent
        if pack_dir not in self._truths:
            self._truths[pack_dir] = schema.load_truth(pack_dir / "truth.json")
        truth = self._truths[pack_dir]
        accept = schema.Status.ACCEPT
        fields = {
            name: schema.Value(text=text, status=accept, page_id=page_id)
            for name, text in truth.pages.get(page_id, {}).items()
        }
        history = [
            schema.Value(text=line, status=accept, page_id=page_id)
            for line in truth.history_lines.get(page_id, [])
        ]
        bill = [
            schema.BillLine(desc, schema.Value(text=amount, status=accept, page_id=page_id))
            for desc, amount in truth.bill_lines.get(page_id, [])
        ]
        return schema.PageReading(page_id, kind, fields, history, bill)


def _pack_dirs(packs_dir: Path) -> list[Path]:
    packs_dir = Path(packs_dir)
    if not packs_dir.is_dir():
        raise FileNotFoundError(f"packs directory not found: {packs_dir}")
    pack_dirs = sorted(
        p
        for p in packs_dir.iterdir()
        if p.is_dir() and (p / "pack.json").is_file() and (p / "truth.json").is_file()
    )
    if not pack_dirs:
        raise ValueError(f"no packs with pack.json and truth.json found in {packs_dir}")
    return pack_dirs


def resolve_policies(packs_dir: Path, policy_dir: Path | None = None) -> dict[str, schema.Policy]:
    """Load the policy of every scored pack up front, so a missing one fails before any reading."""
    policies: dict[str, schema.Policy] = {}
    for pack_dir in _pack_dirs(packs_dir):
        uin = schema.load_manifest(pack_dir / "pack.json").policy_uin
        if uin not in policies:
            policies[uin] = (
                policy.policy_for(uin) if policy_dir is None else policy.policy_for(uin, policy_dir)
            )
    return policies


def current_prompt_ids() -> frozenset[str]:
    """Prompt ids this code sends, over every document kind and every call."""
    return frozenset(spec.prompt_id for kind in schema.DocKind for spec in all_prompts_for(kind))


def check_prompt_versions(recorded: frozenset[str], current: frozenset[str]) -> None:
    """Raise when a non-empty recordings file shares no prompt id with this code."""
    if recorded and not recorded & current:
        raise PromptVersionMismatch(
            f"recordings were made with prompt ids {', '.join(sorted(recorded))}; "
            f"this code uses {', '.join(sorted(current))}. Replay with the code version that "
            "made the recordings, or record again with --live."
        )


def _score_pack(pack_dir: Path, reader: pipeline.Reader, pol: schema.Policy) -> _PackStats:
    manifest = schema.load_manifest(pack_dir / "pack.json")
    truth = schema.load_truth(pack_dir / "truth.json")
    if manifest.pack_id != truth.pack_id:
        raise ValueError(
            f"{pack_dir.name}: pack_id mismatch ({manifest.pack_id!r} vs {truth.pack_id!r})"
        )

    readings = pipeline.read_pack(pack_dir, manifest, reader)
    flags = pipeline.check_pack(readings, pol)
    by_page = {r.page_id: r for r in readings}

    stats = _PackStats(pack_id=truth.pack_id, condition=truth.condition, clean=truth.clean)
    for page_id, truth_fields in truth.pages.items():
        reading = by_page.get(page_id)
        if reading is not None:
            _score_lines(stats, truth, reading)
        else:
            stats.n_history += len(truth.history_lines.get(page_id, []))
            stats.n_bill_lines += len(truth.bill_lines.get(page_id, []))
        for field_name, truth_text in truth_fields.items():
            stats.n_fields += 1
            stats.per_field_total[field_name] += 1
            val = reading.fields.get(field_name) if reading is not None else None
            matched = (
                val is not None
                and val.text is not None
                and normalise(val.text, field_name) == normalise(truth_text, field_name)
            )
            if val is None or val.status == schema.Status.ABSTAIN:
                stats.n_abstain += 1
            elif val.status == schema.Status.REVIEW:
                stats.n_review += 1
            elif val.status == schema.Status.ACCEPT:
                stats.n_accept += 1
                stats.per_field_accept[field_name] += 1
                if not matched:
                    stats.n_wrong_accept += 1
                    stats.per_field_wrong[field_name] += 1

    for issue in truth.issues:
        kind = issue.kind.value
        stats.n_issues += 1
        stats.per_kind_total[kind] += 1
        if _issue_matched(issue, flags):
            stats.n_issues_matched += 1
            stats.per_kind_matched[kind] += 1

    passive = (schema.Group.CANNOT_READ, schema.Group.INFO)
    actionable_flags = [f for f in flags if f.group not in passive]
    stats.n_flags = len(actionable_flags)
    stats.n_flags_matched = sum(
        1 for f in actionable_flags if any(_flag_hits(i, f) for i in truth.issues)
    )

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


def _wilson(k: int, n: int, z: float = _Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials; never zero-width at 0/n or n/n."""
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _wilson_rate(pairs: list[tuple[int, int]]) -> dict[str, float | int | None]:
    k = sum(num for num, _ in pairs)
    n = sum(den for _, den in pairs)
    if n == 0:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    lo, hi = _wilson(k, n)
    return {"value": k / n, "lo": lo, "hi": hi, "n": n}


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

    def boot(pairs: list[tuple[int, int]]) -> dict[str, float | int | None]:
        return _bootstrap_rate(pairs, resamples)

    planted_kinds = sorted({k for s in stats for k in s.per_kind_total})
    per_kind_recall = {
        kind: _wilson_rate(
            [(s.per_kind_matched.get(kind, 0), s.per_kind_total.get(kind, 0)) for s in stats]
        )
        for kind in planted_kinds
    }

    per_field: dict[str, dict[str, Any]] = {}
    for name in sorted({f for s in stats for f in s.per_field_total}):
        counts = [
            (
                s.per_field_total.get(name, 0),
                s.per_field_accept.get(name, 0),
                s.per_field_accept.get(name, 0) - s.per_field_wrong.get(name, 0),
            )
            for s in stats
        ]
        per_field[name] = {
            "n": sum(total for total, _, _ in counts),
            "coverage": boot([(accept, total) for total, accept, _ in counts]),
            "accepted_accuracy": boot([(right, accept) for _, accept, right in counts]),
            "system_accuracy": boot([(right, total) for total, _, right in counts]),
        }

    # Field, line and flag shares cluster within a pack, so their intervals resample whole packs.
    # Issues and clean packs are close to independent trials, so they get Wilson intervals.
    return {
        "n_packs": n_packs,
        "n_clean_packs": sum(1 for s in stats if s.clean),
        "coverage": boot([(s.n_accept, s.n_fields) for s in stats]),
        "accepted_accuracy": boot([(s.n_accept - s.n_wrong_accept, s.n_accept) for s in stats]),
        "system_accuracy": boot([(s.n_accept - s.n_wrong_accept, s.n_fields) for s in stats]),
        "wrong_among_accepted": boot([(s.n_wrong_accept, s.n_accept) for s in stats]),
        "review_share": boot([(s.n_review, s.n_fields) for s in stats]),
        "abstain_share": boot([(s.n_abstain, s.n_fields) for s in stats]),
        "history_line_recall": boot([(s.n_history_matched, s.n_history) for s in stats]),
        "bill_line_recall": boot([(s.n_bill_lines_matched, s.n_bill_lines) for s in stats]),
        "issue_recall": _wilson_rate([(s.n_issues_matched, s.n_issues) for s in stats]),
        "flag_precision": boot([(s.n_flags_matched, s.n_flags) for s in stats]),
        "false_flag_pack_rate": _wilson_rate(
            [(int(s.false_flag), 1) if s.clean else (0, 0) for s in stats]
        ),
        "cannot_read_rate": _wilson_rate(
            [(int(s.cannot_read), 1) if s.clean else (0, 0) for s in stats]
        ),
        "per_kind_recall": per_kind_recall,
        "per_field": per_field,
    }


def evaluate(
    packs_dir: Path,
    reader: pipeline.Reader,
    policy_dir: Path | None = None,
    n_boot: int = 2000,
    seed: int = 0,
    policies: dict[str, schema.Policy] | None = None,
) -> dict[str, Any]:
    """Score the pipeline on all packs with truth.json under packs_dir."""
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    pack_dirs = _pack_dirs(packs_dir)
    if policies is None:
        policies = resolve_policies(packs_dir, policy_dir)

    all_stats = [
        _score_pack(
            pack_dir,
            reader,
            policies[schema.load_manifest(pack_dir / "pack.json").policy_uin],
        )
        for pack_dir in pack_dirs
    ]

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
    label = metrics.get("label")
    title = [f"## {label}", ""] if label else []
    conditions = list(metrics["by_condition"].keys())
    slices = [("overall", metrics["overall"])] + [
        (cond, metrics["by_condition"][cond]) for cond in conditions
    ]

    headers = ["Metric"] + [f"{name} (n={block['n_packs']} packs)" for name, block in slices]
    lines = title + [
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

    lines += [
        "",
        "Single-read and two-read `coverage` are not comparable: one read has no second read to"
        " disagree with. Compare them on `wrong_among_accepted` and `issue_recall`.",
        "",
        "95% intervals: Wilson for issue recall and clean-pack rates; for the rest, a bootstrap"
        " that resamples whole packs.",
    ]

    field_cols = ("coverage", "accepted_accuracy", "system_accuracy")
    lines += [
        "",
        "Per field (overall, scalar fields; a name read from two page kinds counts both):",
        "",
        "| Field | n | " + " | ".join(field_cols) + " |",
        "| --- | --- | " + " | ".join("---" for _ in field_cols) + " |",
    ]
    for name, row in metrics["overall"].get("per_field", {}).items():
        cells = [name, str(row["n"])] + [_fmt_rate(row[col]) for col in field_cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _format_replay_miss(exc: MissingRecording) -> str:
    return (
        f"Replay miss: no recorded output for image={exc.image!s}, "
        f"prompt_id={exc.prompt_id!s}. Run with --live to record it."
    )


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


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
    parser.add_argument(
        "--reads",
        choices=("ab", "a", "b"),
        default="ab",
        help="Both reads with the agreement gate, or one read alone (replays the same recordings).",
    )
    parser.add_argument(
        "--policies", type=Path, default=None, help="Policy YAML directory (default: built in)."
    )
    parser.add_argument(
        "--code-version", default=None, help="Code version to record (default: git SHA)."
    )
    parser.add_argument(
        "--oracle",
        action="store_true",
        help="Run the rules on each pack's answer key instead of model reads (the ceiling).",
    )
    parser.add_argument("--label", default=None, help="Heading for this run in metrics.md.")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    if args.oracle:
        if args.live:
            print("--oracle reads no images; drop --live.", file=sys.stderr)
            return 1
        try:
            metrics = evaluate(
                args.packs, OracleReader(), policies=resolve_policies(args.packs, args.policies)
            )
        except (FileNotFoundError, ValueError) as exc:
            print(exc, file=sys.stderr)
            return 1
        metrics["label"] = args.label or "oracle"
        metrics["reads"] = "oracle"
        metrics["code_version"] = args.code_version or _git_sha()
        metrics["prompt_ids"] = []
        return _write_results(args.out, metrics)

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

    # Every check that needs no model runs before the model loads.
    try:
        policies = resolve_policies(args.packs, args.policies)
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    store = RecordingStore(args.recordings, tag=f"patram-{args.quant}" if args.live else None)
    if not args.live:
        try:
            check_prompt_versions(store.prompt_ids, current_prompt_ids())
        except PromptVersionMismatch as exc:
            print(exc, file=sys.stderr)
            return 1

    patram = PatramBackend(quant=args.quant) if args.live else None
    backend = RecordingBackend(patram, store) if patram is not None else ReplayBackend(store)
    reader = GatedReader(backend, reads=args.reads)

    try:
        metrics = evaluate(args.packs, reader, policies=policies)
    except MissingRecording as exc:
        print(_format_replay_miss(exc), file=sys.stderr)
        return 1

    metrics["label"] = args.label
    metrics["reads"] = args.reads
    metrics["code_version"] = args.code_version or _git_sha()
    metrics["prompt_ids"] = store.served_prompt_ids
    if patram is not None:
        # Written so a check can run in another process, which never has to load the model.
        metrics["vision_dtype"] = patram.vision_dtype
        metrics["unmapped_keys"] = sorted(reader.unmapped_keys)
    pages = sum(len(schema.load_manifest(m).pages) for m in Path(args.packs).glob("*/pack.json"))
    speed = speed_summary(
        store.seconds,
        args.gpu_usd_per_hour,
        # The mean call is averaged over every call, so scale by the calls a page really took.
        calls_per_page=round(len(store.seconds) / pages, 2) if pages else len(args.reads),
        model_load_seconds=patram.load_seconds if patram is not None else None,
    )
    if speed is not None:
        metrics["speed"] = speed
    return _write_results(args.out, metrics, format_speed(speed) if speed is not None else "")


def _write_results(out: Path, metrics: dict[str, Any], extra_md: str = "") -> int:
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    table = format_markdown(metrics) + extra_md
    (out / "metrics.md").write_text(table, encoding="utf-8")
    print(table, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
