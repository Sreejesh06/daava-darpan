"""Pack in, flags out: read every page, then run every rule."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .rules import ALL_RULES
from .schema import DocKind, Flag, PackManifest, PageReading, Policy


class Reader(Protocol):
    def read(self, image: Path, kind: DocKind, page_id: str) -> PageReading: ...


def read_pack(pack_dir: Path, manifest: PackManifest, reader: Reader) -> list[PageReading]:
    return [reader.read(pack_dir / p.image, p.kind, p.page_id) for p in manifest.pages]


def check_pack(readings: list[PageReading], policy: Policy) -> list[Flag]:
    return [flag for rule in ALL_RULES for flag in rule(readings, policy)]
