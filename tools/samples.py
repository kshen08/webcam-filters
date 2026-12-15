"""Shared helpers for loading recorded samples."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from webcam_filters.config import Config, resolve_path  # noqa: E402
from webcam_filters.detection import DetectionResults, Hand  # noqa: E402


def load_sessions(paths: list[str] | None = None) -> list[tuple[Path, str, list[DetectionResults]]]:
    """Return [(file, label, [DetectionResults per frame]), ...]."""
    config = Config()
    if paths:
        files = [Path(p) for p in paths]
    else:
        files = sorted(resolve_path(config.get("recording.samples_dir", "samples")).glob("*.jsonl"))
    sessions = []
    for f in files:
        frames, label = [], None
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            label = d["label"]
            frames.append(DetectionResults(d["frame_width"], d["frame_height"], d.get("t", 0.0),
                                           [Hand.from_json(h) for h in d["hands"]]))
        if frames:
            sessions.append((f, label, frames))
    return sessions
