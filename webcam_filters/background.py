"""Background plate calibration: countdown, capture, median."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

MAX_SAMPLES = 15  # median over this many evenly spaced frames


class BackgroundCalibrator:
    IDLE, COUNTDOWN, CAPTURING, PROCESSING = "idle", "countdown", "capturing", "processing"

    def __init__(self, countdown_s: float, capture_s: float, save_path: Path):
        self.countdown_s = countdown_s
        self.capture_s = capture_s
        self.save_path = save_path
        self.phase = self.IDLE
        self._t0 = 0.0
        self._frames: list[np.ndarray] = []
        self._last_grab = 0.0
        self._result: np.ndarray | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self.phase != self.IDLE

    def start(self, now: float) -> None:
        self.phase = self.COUNTDOWN
        self._t0 = now
        self._frames = []

    def cancel(self) -> None:
        self.phase = self.IDLE
        self._frames = []

    def message(self, now: float) -> str:
        if self.phase == self.COUNTDOWN:
            return f"Step out of frame... {max(0.0, self.countdown_s - (now - self._t0)):.0f}"
        if self.phase == self.CAPTURING:
            pct = min(100, int(100 * (now - self._t0) / max(1e-3, self.capture_s)))
            return f"Capturing background {pct}%  (stay out of frame)"
        if self.phase == self.PROCESSING:
            return "Processing background..."
        return ""

    def update(self, frame: np.ndarray, now: float) -> np.ndarray | None:
        """Feed a frame. Returns the finished plate once, else None."""
        if self.phase == self.COUNTDOWN and now - self._t0 >= self.countdown_s:
            self.phase = self.CAPTURING
            self._t0 = now
            self._last_grab = 0.0
        if self.phase == self.CAPTURING:
            if now - self._last_grab >= self.capture_s / MAX_SAMPLES:
                self._frames.append(frame.copy())
                self._last_grab = now
            if now - self._t0 >= self.capture_s and self._frames:
                self.phase = self.PROCESSING
                frames, self._frames = self._frames, []
                # Median is slow-ish at 720p; do it off the video thread.
                threading.Thread(target=self._compute, args=(frames,), daemon=True).start()
        if self.phase == self.PROCESSING:
            with self._lock:
                result, self._result = self._result, None
            if result is not None:
                self.phase = self.IDLE
                return result
        return None

    def _compute(self, frames: list[np.ndarray]) -> None:
        plate = np.median(np.stack(frames), axis=0).astype(np.uint8)
        try:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.save_path), plate)
        except Exception as exc:  # saving is best-effort
            print(f"[calibration] could not save plate: {exc}")
        with self._lock:
            self._result = plate


def load_plate(path: Path, size: tuple[int, int]) -> np.ndarray | None:
    if not path.exists():
        return None
    img = cv2.imread(str(path))
    if img is None:
        return None
    w, h = size
    if img.shape[1] != w or img.shape[0] != h:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return img
