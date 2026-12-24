"""CLI entrypoint for generating synthetic hospital claim packs."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from . import generate
from .content import PLANTABLE_KINDS


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, generate claim packs, and print a one-line summary."""
    parser = argparse.ArgumentParser(
        prog="python -m daava_darpan.synth",
        description="Generate synthetic hospital claim packs with ground truth.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory for packs.")
    parser.add_argument("--n", type=int, default=30, help="Number of render packs to generate.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for determinism.")
    parser.add_argument(
        "--simulated-photo",
        action="store_true",
        help="Also write simulated_photo packs with degraded copies of each page.",
    )
    parser.add_argument(
        "--heldout",
        action="store_true",
        help="Phrase history, onsets and diagnoses with the held-out wording set.",
    )
    args = parser.parse_args(argv)

    truths = generate(
        args.out,
        n=args.n,
        seed=args.seed,
        simulated_photo=args.simulated_photo,
        heldout=args.heldout,
    )
    total_pages = sum(len(t.pages) for t in truths)
    counts = Counter(issue.kind for t in truths for issue in t.issues)
    per_kind = ", ".join(f"{k.value}={counts[k]}" for k in PLANTABLE_KINDS)
    print(f"packs={len(truths)} pages={total_pages} issues({per_kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
