"""Append-only JSONL store for raw model outputs keyed by image, prompt id, and prompt hash."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _image_sha256(image: Path) -> str:
    return hashlib.sha256(Path(image).read_bytes()).hexdigest()


def _prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


class RecordingStore:
    """Append-only JSONL recording store where the last write for a key wins.

    `tag` names the model setup (e.g. "patram-nf4"). A store opened with a tag refuses a file
    holding records made under another tag, so outputs of two setups are never mixed.

    `seconds` and `served_prompt_ids` describe only the records served in this run (read back
    with `get` or written with `put`), not everything the file holds.
    """

    def __init__(self, path: Path, tag: str | None = None) -> None:
        self.path = Path(path)
        self.tag = tag
        self._records: dict[str, str] = {}
        self._prompt_ids: dict[str, str] = {}
        self._seconds: dict[str, float] = {}
        self._served: dict[str, None] = {}  # insertion-ordered set
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                entry = json.loads(stripped)
                found = entry.get("tag")
                if self.tag is not None and found is not None and found != self.tag:
                    raise ValueError(
                        f"{self.path} holds outputs recorded as {found!r}, not {self.tag!r};"
                        " use a separate recordings file per model setup"
                    )
                self._remember(
                    entry["key"], entry["prompt_id"], entry["output"], entry.get("seconds")
                )

    def _remember(self, key: str, prompt_id: str, output: str, seconds: float | None) -> None:
        self._records[key] = output
        self._prompt_ids[key] = prompt_id
        if seconds is None:
            self._seconds.pop(key, None)
        else:
            self._seconds[key] = float(seconds)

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

    def get(self, image: Path, prompt_id: str, prompt: str) -> str | None:
        """Return the stored raw output for an image, prompt id, and prompt text, or None."""
        key = f"{_image_sha256(image)}:{prompt_id}:{_prompt_sha256(prompt)}"
        output = self._records.get(key)
        if output is not None:
            self._served[key] = None
        return output

    def put(
        self, image: Path, prompt_id: str, prompt: str, output: str, seconds: float | None = None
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
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._remember(key, prompt_id, output, record.get("seconds"))
        self._served[key] = None
