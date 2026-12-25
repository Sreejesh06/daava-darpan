"""Pack in, flags out: read every page, then run every rule."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from .rules import ALL_RULES
from .schema import DocKind, Flag, PackManifest, PageReading, PageRef, Policy


class Reader(Protocol):
    def read(self, image: Path, kind: DocKind, page_id: str) -> PageReading: ...


def photo_pages(photos: Sequence[Path], kinds: Sequence[DocKind]) -> list[PageRef]:
    """Number loose photos p1, p2 ... in the order given, one document kind per photo."""
    if len(photos) != len(kinds):
        raise ValueError(f"{len(photos)} photos but {len(kinds)} kinds")
    pairs = zip(photos, kinds, strict=True)
    return [PageRef(f"p{i}", kind, str(photo)) for i, (photo, kind) in enumerate(pairs, 1)]


def read_pages(base: Path, pages: Sequence[PageRef], reader: Reader) -> list[PageReading]:
    """Read pages whose image paths are relative to base (an absolute image path ignores it)."""
    return [reader.read(Path(base) / p.image, p.kind, p.page_id) for p in pages]


def read_pack(pack_dir: Path, manifest: PackManifest, reader: Reader) -> list[PageReading]:
    return read_pages(pack_dir, manifest.pages, reader)


def check_pack(readings: list[PageReading], policy: Policy) -> list[Flag]:
    return [flag for rule in ALL_RULES for flag in rule(readings, policy)]
