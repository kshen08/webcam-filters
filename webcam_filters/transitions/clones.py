"""Clone yourself: copies of you slide out to your left and right."""

from __future__ import annotations

import time
from collections import deque

import cv2
import numpy as np

from webcam_filters.transitions import Transition, register_transition

DEFAULTS = {
    "count_per_side": 1,     # clones on each side
    "spacing": 0.28,         # horizontal distance between neighbours, as a fraction of frame width
    "scale": 0.92,           # each step outward is this much smaller (reads as standing further back)
    "opacity": 1.0,          # final clone opacity
    "delay_s": 0.0,          # >0: each step outward lags this much further behind you in time
    "edge_tighten": [0.45, 0.95],  # remap the soft mask edge so clones don't drag a halo of background
}


@register_transition
class Clones(Transition):
    name = "clones"
    display_name = "Clones (left and right)"
    requires_background = False
    state_labels = {"visible": "normal", "fading out": "cloning", "invisible": "cloned", "fading in": "merging"}

    def __init__(self, options: dict | None = None):
        super().__init__({**DEFAULTS, **(options or {})})
        self._history: deque[tuple[float, np.ndarray, np.ndarray]] = deque()

    # -- helpers -------------------------------------------------------------------
    def _remember(self, frame: np.ndarray, mask: np.ndarray) -> None:
        """Keep recent frames for the optional time delay."""
        horizon = float(self.options["delay_s"]) * int(self.options["count_per_side"])
        if horizon <= 0:
            self._history.clear()
            return
        now = time.monotonic()
        self._history.append((now, frame.copy(), mask.copy()))
        while self._history and now - self._history[0][0] > horizon + 0.1:
            self._history.popleft()

    def _source(self, step: int, frame: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        delay = float(self.options["delay_s"]) * step
        if delay <= 0 or not self._history:
            return frame, mask
        target = time.monotonic() - delay
        for t, f, m in self._history:  # oldest first; take the first frame at/after the target time
            if t >= target:
                return f, m
        return frame, mask

    @staticmethod
    def _locate(mask: np.ndarray) -> tuple[int, int, int, int, float, float] | None:
        """Person bounding box (x0, y0, x1, y1), horizontal centre and lowest row, from a small copy."""
        h, w = mask.shape
        f = 8
        small = cv2.resize(mask, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
        m = cv2.moments(small)
        if m["m00"] < 1.0:
            return None
        cols = np.flatnonzero(small.max(axis=0) > 0.02)
        rows = np.flatnonzero(small.max(axis=1) > 0.02)
        core = np.flatnonzero(small.max(axis=1) > 0.5)
        x0, x1 = max(0, (cols[0] - 1) * f), min(w, (cols[-1] + 2) * f)
        y0, y1 = max(0, (rows[0] - 1) * f), min(h, (rows[-1] + 2) * f)
        bottom = min(h, (core[-1] + 1) * f) if len(core) else y1
        return x0, y0, x1, y1, m["m10"] / m["m00"] * f, float(bottom)

    # -- transition ----------------------------------------------------------------
    def apply(self, frame, mask, background, progress):
        o = self.options
        self._remember(frame, mask)
        h, w = frame.shape[:2]
        lo, hi = o["edge_tighten"]
        alpha_gain = float(o["opacity"]) * min(1.0, progress * 2.0)  # solid by mid-slide
        out = frame.copy()
        # Draw the outermost clones first so nearer ones overlap them.
        for step in range(int(o["count_per_side"]), 0, -1):
            src_frame, src_mask = self._source(step, frame, mask)
            loc = self._locate(src_mask)
            if loc is None:
                continue
            x0, y0, x1, y1, cx, base_y = loc
            # Work on the person's bounding box only.
            crop = src_frame[y0:y1, x0:x1]
            tight = np.clip((src_mask[y0:y1, x0:x1] - lo) * (255.0 / max(1e-3, hi - lo)), 0, 255).astype(np.uint8)
            s = 1.0 - (1.0 - float(o["scale"])) * step * progress
            for side in (-1, 1):
                dx = side * step * float(o["spacing"]) * w * progress
                # Scale about the person's base point, then slide sideways.
                tx, ty = (1 - s) * cx + dx, (1 - s) * base_y
                # Destination box of the crop, clipped to the frame.
                dx0, dy0 = int(np.floor(s * x0 + tx)), int(np.floor(s * y0 + ty))
                dx1, dy1 = int(np.ceil(s * x1 + tx)) + 1, int(np.ceil(s * y1 + ty)) + 1
                rx0, ry0, rx1, ry1 = max(0, dx0), max(0, dy0), min(w, dx1), min(h, dy1)
                if rx1 <= rx0 or ry1 <= ry0:
                    continue
                # Map crop coords -> destination ROI coords.
                M = np.float32([[s, 0, s * x0 + tx - rx0], [0, s, s * y0 + ty - ry0]])
                size = (rx1 - rx0, ry1 - ry0)
                wf = cv2.warpAffine(crop, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                wa = cv2.warpAffine(tight, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                a = wa.astype(np.float32) * (alpha_gain / 255.0)
                roi = out[ry0:ry1, rx0:rx1]
                out[ry0:ry1, rx0:rx1] = cv2.blendLinear(wf, roi, a, 1.0 - a)
        # The real you stays in front of your clones.
        loc = self._locate(mask)
        if loc is not None:
            x0, y0, x1, y1 = loc[:4]
            m = np.ascontiguousarray(mask[y0:y1, x0:x1])
            out[y0:y1, x0:x1] = cv2.blendLinear(np.ascontiguousarray(frame[y0:y1, x0:x1]),
                                                np.ascontiguousarray(out[y0:y1, x0:x1]), m, 1.0 - m)
        return out
