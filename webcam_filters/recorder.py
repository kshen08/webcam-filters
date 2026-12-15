"""Record labelled hand-landmark samples (gesture vs. not gesture) as JSONL."""

from __future__ import annotations

import json
import time
from pathlib import Path

from webcam_filters.detection import DetectionResults


class SampleRecorder:
    def __init__(self, samples_dir: Path):
        self.samples_dir = samples_dir
        self.label: str | None = None  # "gesture" | "not_gesture"
        self.count = 0
        self._fh = None

    @property
    def active(self) -> bool:
        return self.label is not None

    def toggle(self, label: str) -> None:
        if self.label == label:
            self.stop()
        else:
            self.stop()
            self.start(label)

    def start(self, label: str) -> None:
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        path = self.samples_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{label}.jsonl"
        self._fh = path.open("a")
        self.label = label
        self.count = 0
        print(f"[recorder] recording '{label}' samples -> {path}")

    def stop(self) -> None:
        if self._fh:
            self._fh.close()
            print(f"[recorder] stopped '{self.label}' after {self.count} frames")
        self._fh = None
        self.label = None

    def write(self, results: DetectionResults) -> None:
        if not self._fh:
            return
        self._fh.write(json.dumps({
            "label": self.label,
            "t": round(results.timestamp, 3),
            "frame_width": results.frame_width,
            "frame_height": results.frame_height,
            "hands": [h.to_json() for h in results.hands],
        }) + "\n")
        self.count += 1
