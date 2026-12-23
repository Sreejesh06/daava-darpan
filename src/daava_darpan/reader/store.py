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
    """Append-only JSONL recording store where the last write for a key wins."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._records: dict[str, str] = {}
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
                self._records[entry["key"]] = entry["output"]

    def get(self, image: Path, prompt_id: str, prompt: str) -> str | None:
        """Return the stored raw output for an image, prompt id, and prompt text, or None."""
        key = f"{_image_sha256(image)}:{prompt_id}:{_prompt_sha256(prompt)}"
        return self._records.get(key)

    def put(self, image: Path, prompt_id: str, prompt: str, output: str) -> None:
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
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._records[key] = output
