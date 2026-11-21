"""Append-only annotations attached to a recorded run."""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path


class AnnotationStore:
    def __init__(self, run_dir: Path):
        self.path = Path(run_dir) / "annotations.ndjson"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def add(self, target, text: str, evidence=None, author: str = "user", supersedes=None):
        if author not in ("agent", "user"):
            raise ValueError("author must be 'agent' or 'user'")
        item = {"id": uuid.uuid4().hex, "created": datetime.now(timezone.utc).isoformat(),
                "author": author, "target": target, "text": str(text), "evidence": evidence or []}
        if supersedes is not None:
            item["supersedes"] = str(supersedes)
        line = json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line)
            f.flush()
        return item

    def list(self):
        if not self.path.is_file():
            return []
        items = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append(json.loads(line))
        superseded = {item.get("supersedes") for item in items if item.get("supersedes")}
        latest = {}
        for item in items:
            latest[item["id"]] = item
        return [item for item in latest.values() if item["id"] not in superseded]


def add(run_dir: Path, target, text: str, evidence=None, author: str = "user", supersedes=None):
    return AnnotationStore(run_dir).add(target, text, evidence, author, supersedes)


def list(run_dir: Path):
    return AnnotationStore(run_dir).list()
