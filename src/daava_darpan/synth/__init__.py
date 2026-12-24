"""Synthetic claim packs with planted issues and ground truth."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

from PIL import Image

from ..schema import FlagKind, PackManifest, PackTruth, PageRef, PlantedIssue, dump
from .content import (
    DECLARED_HTN_POLICY_UIN,
    ISSUE_PLANTERS,
    PLANTABLE_KINDS,
    POLICY_UIN,
    POLICY_UINS,
    STANDARD,
    PackContent,
    build_clean_pack,
)
from .degrade import simulate_photo
from .heldout import HELDOUT
from .render import render_page

MIN_PER_KIND_AT_24 = 3


def _policy_for_kinds(kinds: list[FlagKind], rng: random.Random) -> str:
    """Onsets are planted against SAMPLE-HEALTH-001's start date; longer cover would rightly
    not flag them. A long-standing condition is planted under 001 (inside the wait) or 003
    (undeclared, past the wait); plant_ped_phrase moves a 003 pack outside that window to 001.
    """
    if FlagKind.ONSET_BEFORE_POLICY in kinds:
        return POLICY_UIN
    if FlagKind.PED_PHRASE in kinds:
        return rng.choice((POLICY_UIN, DECLARED_HTN_POLICY_UIN))
    return rng.choice(POLICY_UINS)


def _plan_pack_issues(n: int, clean_share: float, rng: random.Random) -> list[list[FlagKind]]:
    """Assign 0 issues to clean_share of packs and 1-3 distinct issues to the rest."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not 0.0 <= clean_share <= 1.0:
        raise ValueError(f"clean_share must be in [0, 1], got {clean_share}")

    n_clean = min(n, max(0, round(n * clean_share)))
    n_dirty = n - n_clean
    need_min_coverage = n >= 24
    min_required_slots = len(PLANTABLE_KINDS) * MIN_PER_KIND_AT_24

    if need_min_coverage and (n_dirty < MIN_PER_KIND_AT_24 or n_dirty * 3 < min_required_slots):
        raise ValueError(
            f"n={n} with clean_share={clean_share} leaves only {n_dirty} issue packs; "
            f"cannot plant each of {len(PLANTABLE_KINDS)} kinds {MIN_PER_KIND_AT_24} times"
        )

    counts = [rng.randint(1, 3) for _ in range(n_dirty)]
    if need_min_coverage:
        while sum(counts) < min_required_slots:
            growable = [i for i, c in enumerate(counts) if c < 3]
            counts[rng.choice(growable)] += 1

    dirty_plans: list[list[FlagKind]] = [[] for _ in range(n_dirty)]
    if need_min_coverage:
        # Place 3 copies of every kind across packs with highest remaining capacity so every
        # pack stays balanced and no pack receives duplicate kinds.
        kinds_order = list(PLANTABLE_KINDS)
        rng.shuffle(kinds_order)
        for kind in kinds_order:
            eligible = [
                i
                for i in range(n_dirty)
                if len(dirty_plans[i]) < counts[i] and kind not in dirty_plans[i]
            ]
            rng.shuffle(eligible)
            eligible.sort(key=lambda i: counts[i] - len(dirty_plans[i]), reverse=True)
            for idx in eligible[:MIN_PER_KIND_AT_24]:
                dirty_plans[idx].append(kind)

    for idx in range(n_dirty):
        remaining = counts[idx] - len(dirty_plans[idx])
        if remaining > 0:
            pool = [k for k in PLANTABLE_KINDS if k not in dirty_plans[idx]]
            dirty_plans[idx].extend(rng.sample(pool, k=remaining))

    all_plans: list[list[FlagKind]] = [[] for _ in range(n_clean)] + dirty_plans
    rng.shuffle(all_plans)
    return all_plans


def _apply_issues(
    pack: PackContent,
    kinds: list[FlagKind],
    rng: random.Random,
) -> list[PlantedIssue]:
    """Mutate pack content for each FlagKind, applying bill total mismatch last."""
    ordered = sorted(kinds, key=lambda k: k is FlagKind.BILL_TOTAL_MISMATCH)
    return [ISSUE_PLANTERS[kind](pack, rng) for kind in ordered]


def _write_pack(
    out_dir: Path,
    pack: PackContent,
    issues: list[PlantedIssue],
    condition: str,
    images: dict[str, Image.Image],
) -> PackTruth:
    pack_dir = out_dir / pack.pack_id
    pack_dir.mkdir(parents=True, exist_ok=True)

    refs: list[PageRef] = []
    for page in pack.pages:
        filename = f"{page.page_id}.png"
        images[page.page_id].save(pack_dir / filename, format="PNG")
        refs.append(PageRef(page.page_id, page.kind, filename))

    manifest = PackManifest(pack.pack_id, refs, pack.policy_uin)
    truth = PackTruth(
        pack_id=pack.pack_id,
        condition=condition,
        pages={p.page_id: dict(p.fields) for p in pack.pages},
        history_lines={p.page_id: list(p.history_lines) for p in pack.pages},
        bill_lines={
            p.page_id: [[desc, str(amount)] for desc, amount in p.bill_lines]
            for p in pack.pages
            if p.bill_lines
        },
        issues=list(issues),
    )
    dump(manifest, pack_dir / "pack.json")
    dump(truth, pack_dir / "truth.json")
    return truth


def generate(
    out_dir: Path,
    n: int,
    seed: int,
    clean_share: float = 1 / 3,
    *,
    simulated_photo: bool = False,
    heldout: bool = False,
) -> list[PackTruth]:
    """Generate n synthetic claim packs into out_dir and return their PackTruth records.

    heldout=True phrases history, onsets and diagnoses with synth/heldout.py instead.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    plans = _plan_pack_issues(n, clean_share, rng)
    width = max(3, len(str(n)))
    render_truths: list[PackTruth] = []
    all_truths: list[PackTruth] = []

    for idx, kinds in enumerate(plans, start=1):
        pack_id = f"pack_{idx:0{width}d}"
        pack_rng = random.Random(rng.randrange(1 << 32))
        uin = _policy_for_kinds(kinds, pack_rng)
        pack = build_clean_pack(
            pack_id, pack_rng, policy_uin=uin, wording=HELDOUT if heldout else STANDARD
        )
        issues = _apply_issues(pack, kinds, pack_rng)

        rendered = {
            page.page_id: render_page(page, seed=pack_rng.randrange(1 << 32)) for page in pack.pages
        }
        truth = _write_pack(out_dir, pack, issues, "render", rendered)
        render_truths.append(truth)
        all_truths.append(truth)

        if simulated_photo:
            photo_pack = PackContent(
                pack_id=f"{pack_id}_photo",
                pages=pack.pages,
                policy_uin=pack.policy_uin,
                wording=pack.wording,
            )
            degraded = {
                pid: simulate_photo(img, random.Random(pack_rng.randrange(1 << 32)))
                for pid, img in rendered.items()
            }
            photo_truth = _write_pack(out_dir, photo_pack, issues, "simulated_photo", degraded)
            all_truths.append(photo_truth)

    if n >= 24:
        counts = Counter(issue.kind for t in render_truths for issue in t.issues)
        for kind in PLANTABLE_KINDS:
            assert counts[kind] >= MIN_PER_KIND_AT_24, (
                f"expected >= {MIN_PER_KIND_AT_24} instances of {kind.value}, got {counts[kind]}"
            )

    return all_truths


__all__ = ["generate"]
