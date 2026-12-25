"""Append-only JSONL store for raw model outputs keyed by image, prompt id, and prompt hash."""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path


def _image_sha256(image: Path) -> str:
    return hashlib.sha256(Path(image).read_bytes()).hexdigest()


def _prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


class RecordingStore:
    """Append-only JSONL recording store where the last write for a key wins.

    `tag` names the model setup (e.g. "patram-nf4"). A store opened with a tag refuses a file
    holding records made under another tag, so outputs of two setups are never mixed.

    `seconds`, `new_tokens` and `served_prompt_ids` describe only the records served in this run
    (read back with `get` or written with `put`), not everything the file holds.

    An unparseable final line (a write cut short by a crash) is skipped with a warning and cut
    from the file before the next write; an unparseable line anywhere else raises.
    """

    def __init__(self, path: Path, tag: str | None = None) -> None:
        self.path = Path(path)
        self.tag = tag
        self._records: dict[str, str] = {}
        self._prompt_ids: dict[str, str] = {}
        self._seconds: dict[str, float] = {}
        self._new_tokens: dict[str, int] = {}
        self._truncate_at: int | None = None  # byte offset of a cut-short final line
        self._served: dict[str, None] = {}  # insertion-ordered set
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        lines = self.path.read_bytes().split(b"\n")
        last = max((i for i, line in enumerate(lines) if line.strip()), default=-1)
        offset = 0
        for i, line in enumerate(lines):
            start, offset = offset, offset + len(line) + 1
            stripped = line.strip()
            if not stripped:
                continue
            try:
                entry = json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                if i != last:
                    raise
                warnings.warn(
                    f"{self.path} line {i + 1} is cut short and was skipped; it is removed"
                    " before the next recording is written",
                    stacklevel=3,
                )
                self._truncate_at = start
                break
            found = entry.get("tag")
            if self.tag is not None and found is not None and found != self.tag:
                raise ValueError(
                    f"{self.path} holds outputs recorded as {found!r}, not {self.tag!r};"
                    " use a separate recordings file per model setup"
                )
            self._remember(
                entry["key"],
                entry["prompt_id"],
                entry["output"],
                entry.get("seconds"),
                entry.get("new_tokens"),
            )

    def _remember(
        self,
        key: str,
        prompt_id: str,
        output: str,
        seconds: float | None,
        new_tokens: int | None = None,
    ) -> None:
        self._records[key] = output
        self._prompt_ids[key] = prompt_id
        if seconds is None:
            self._seconds.pop(key, None)
        else:
            self._seconds[key] = float(seconds)
        if new_tokens is None:
            self._new_tokens.pop(key, None)
        else:
            self._new_tokens[key] = int(new_tokens)

    @property
    def prompt_ids(self) -> frozenset[str]:
        """Every prompt id the file holds outputs for."""
        return frozenset(self._prompt_ids.values())

    @property
    def served_prompt_ids(self) -> list[str]:
        """Sorted prompt ids of the records served in this run."""
        return sorted({self._prompt_ids[key] for key in self._served})

    @property
    def seconds(self) -> list[float]:
        """Recorded call timings of the records served in this run, one per record."""
        return [self._seconds[key] for key in self._served if key in self._seconds]

    @property
    def new_tokens(self) -> list[int]:
        """Generated token counts of the records served in this run, where they were recorded."""
        return [self._new_tokens[key] for key in self._served if key in self._new_tokens]

    def get(self, image: Path, prompt_id: str, prompt: str) -> str | None:
        """Return the stored raw output for an image, prompt id, and prompt text, or None."""
        key = f"{_image_sha256(image)}:{prompt_id}:{_prompt_sha256(prompt)}"
        output = self._records.get(key)
        if output is not None:
            self._served[key] = None
        return output

    def put(
        self,
        image: Path,
        prompt_id: str,
        prompt: str,
        output: str,
        seconds: float | None = None,
        new_tokens: int | None = None,
    ) -> None:
        """Append a raw model output for an image, prompt id, and prompt text to the store."""
        digest = _image_sha256(image)
        prompt_hash = _prompt_sha256(prompt)
        key = f"{digest}:{prompt_id}:{prompt_hash}"
        record = {
            "key": key,
            "prompt_id": prompt_id,
            "prompt_sha256": prompt_hash,
            "image_sha256": digest,
            "output": output,
        }
        if self.tag is not None:
            record["tag"] = self.tag
        if seconds is not None:
            record["seconds"] = round(seconds, 3)
        if new_tokens is not None:
            record["new_tokens"] = int(new_tokens)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._truncate_at is not None:
            with self.path.open("r+b") as fh:
                fh.truncate(self._truncate_at)
            self._truncate_at = None
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._remember(key, prompt_id, output, record.get("seconds"), record.get("new_tokens"))
        self._served[key] = None
