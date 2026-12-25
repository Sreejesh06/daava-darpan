"""Photos in, family report out: check a family's own pages against their policy.

    python -m daava_darpan.check --photos summary.jpg bill.jpg \
        --policy SAMPLE-HEALTH-001 --recordings recordings/family.jsonl --out report.html

Without --live the pages are replayed from --recordings; with --live Patram reads them and every
raw output is appended to --recordings, so the same photos replay later without a GPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from .pipeline import check_pack, photo_pages, read_pages
from .policy import POLICY_DIR, load_policy, policy_for
from .report import render_report
from .schema import DocKind, Policy

# DocKind values, plus the short name people use for a discharge summary.
KIND_NAMES: dict[str, DocKind] = {k.value: k for k in DocKind} | {
    "summary": DocKind.DISCHARGE_SUMMARY
}


class InputError(ValueError):
    """A command-line input the run cannot start with."""


def parse_kinds(text: str) -> list[DocKind]:
    kinds = []
    for name in text.split(","):
        kind = KIND_NAMES.get(name.strip().lower())
        if kind is None:
            raise InputError(f"unknown kind {name.strip()!r}; use one of {', '.join(KIND_NAMES)}")
        kinds.append(kind)
    return kinds


def resolve_policy(text: str) -> Policy:
    """A shipped policy id (e.g. SAMPLE-HEALTH-001) or a path to a policy YAML file."""
    path = Path(text)
    if path.suffix.lower() in (".yaml", ".yml") or path.is_file():
        if not path.is_file():
            raise InputError(f"policy file not found: {path}")
        try:
            return load_policy(path)
        except (KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
            raise InputError(f"cannot load policy {path}: {exc}") from None
    try:
        return policy_for(text)
    except FileNotFoundError:
        shipped = ", ".join(sorted(p.stem for p in POLICY_DIR.glob("*.yaml")))
        raise InputError(
            f"unknown policy {text!r}; give a policy YAML path or one of: {shipped}"
        ) from None


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _validate(args: argparse.Namespace) -> tuple[list[DocKind] | None, Policy]:
    kinds = None if args.kinds is None else parse_kinds(args.kinds)
    if kinds is not None and len(kinds) != len(args.photos):
        raise InputError(
            f"{_plural(len(args.photos), 'photo')} but {_plural(len(kinds), 'kind')};"
            " give one kind per photo, in the same order"
        )
    for photo in args.photos:
        if not photo.is_file():
            raise InputError(f"photo not found: {photo}")
    if args.recordings is None:
        if args.live:
            raise InputError("--live needs --recordings FILE.jsonl to save what the model read")
        raise InputError("give --recordings FILE.jsonl to replay, or --live to read the photos")
    if not args.live and not args.recordings.is_file():
        raise InputError(f"recordings file not found: {args.recordings}; run with --live first")
    return kinds, resolve_policy(args.policy)


def _name_pages(backend, photos: list[Path]) -> tuple[list[Path], list[DocKind], list[str]]:
    """Ask Patram which claim paper each photo is; photos that are none of them are left out."""
    from .reader import classify_page

    kept, kinds, left_out = [], [], []
    for photo in photos:
        kind = classify_page(backend, photo)
        if kind is None:
            print(f"{photo.name}: not a discharge summary, bill or prescription; not checked")
            left_out.append(photo.name)
        else:
            print(f"{photo.name}: {kind.value}")
            kept.append(photo)
            kinds.append(kind)
    return kept, kinds, left_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check a family's discharge papers and write a one-page report."
    )
    parser.add_argument("--photos", type=Path, nargs="+", required=True, help="page images")
    parser.add_argument(
        "--kinds",
        help=f"one per photo, comma separated: {', '.join(KIND_NAMES)};"
        " leave out to have Patram name each page",
    )
    parser.add_argument("--policy", required=True, help="shipped policy id or policy YAML path")
    parser.add_argument("--live", action="store_true", help="read the photos with Patram")
    parser.add_argument(
        "--quant", choices=("nf4", "int8", "fp16"), default="nf4", help="weights for --live"
    )
    parser.add_argument(
        "--recordings", type=Path, help="raw model outputs (JSONL) to replay or extend"
    )
    parser.add_argument("--reads", choices=("ab", "a", "b"), default="ab")
    parser.add_argument("--out", type=Path, required=True, help="report HTML to write")
    args = parser.parse_args(argv)

    # Imported here so this module loads without the reader; torch loads only with --live.
    from .evaluate import PromptVersionMismatch, check_prompt_versions, current_prompt_ids
    from .reader import GatedReader, MissingRecording, RecordingStore, ReplayBackend

    try:
        kinds, policy = _validate(args)
        store = RecordingStore(args.recordings, tag=f"patram-{args.quant}" if args.live else None)
        if not args.live:
            check_prompt_versions(store.prompt_ids, current_prompt_ids())
    except (InputError, PromptVersionMismatch, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1

    if args.live:
        from .reader import PatramBackend, RecordingBackend

        backend = RecordingBackend(PatramBackend(quant=args.quant), store)
    else:
        backend = ReplayBackend(store)
    try:
        photos, not_checked = list(args.photos), []
        if kinds is None:
            photos, kinds, not_checked = _name_pages(backend, args.photos)
            if not photos:
                print(
                    "none of the photos looks like a discharge summary, a hospital bill or a"
                    " prescription; give --kinds to say which each one is",
                    file=sys.stderr,
                )
                return 1
        pages = photo_pages(photos, kinds)
        readings = read_pages(Path(), pages, GatedReader(backend, reads=args.reads))
    except MissingRecording as exc:
        print(
            f"Replay miss: {args.recordings} has no recorded output for {exc.image}"
            f" ({exc.prompt_id}). Recordings match photos by their exact bytes, so use the same"
            " file that was recorded, or run with --live to read it.",
            file=sys.stderr,
        )
        return 1

    flags = check_pack(readings, policy)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_report(flags, policy, pages, not_checked), encoding="utf-8")
    print(f"Wrote {args.out}: {_plural(len(pages), 'page')}, {_plural(len(flags), 'flag')}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
