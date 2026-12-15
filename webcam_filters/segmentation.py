"""Person segmentation with temporal smoothing and feathered edges."""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from webcam_filters.config import resolve_path
from webcam_filters.models import ensure_model


class PersonSegmenter:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        path = ensure_model(resolve_path(cfg["model_path"]))
        self._seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        ))
        self._prev: np.ndarray | None = None
        self._last_ts = -1
        self.small_mask: np.ndarray | None = None  # smoothed, low-res, pre-feather (for debug)

    def process(self, frame_bgr: np.ndarray, ts_ms: int) -> np.ndarray:
        """Return a feathered float32 mask (H, W) in [0, 1] matching ``frame_bgr``."""
        h, w = frame_bgr.shape[:2]
        sw = int(self.cfg["input_width"])
        sh = max(1, round(sw * h / w))
        small = cv2.cvtColor(cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        ts_ms = max(ts_ms, self._last_ts + 1)  # VIDEO mode needs strictly increasing timestamps
        self._last_ts = ts_ms
        res = self._seg.segment_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)), ts_ms)
        m = np.array(res.confidence_masks[0].numpy_view(), dtype=np.float32).reshape(sh, sw)

        # Temporal smoothing (EMA) to suppress flicker.
        s = float(self.cfg["temporal_smoothing"])
        if self._prev is not None and self._prev.shape == m.shape and s > 0:
            m = s * self._prev + (1.0 - s) * m
        self._prev = m

        # Contrast stretch the soft confidence into a cleaner matte.
        lo, hi = float(self.cfg["mask_low"]), float(self.cfg["mask_high"])
        conf = m
        m = np.clip((m - lo) / max(1e-3, hi - lo), 0.0, 1.0)
        if self.cfg.get("solidify", True):
            m = self._solidify(m, conf)
        self.small_mask = m

        # Grow the mask a little (covers hair / edge halos), then feather it.
        # Done at low resolution for speed; sizes are given in output pixels.
        scale = sw / w
        d = int(round(self.cfg["mask_dilate_px"] * scale))
        if d > 0:
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)))
        f = self.cfg["feather_px"] * scale
        if f > 0.5:
            m = cv2.GaussianBlur(m, (0, 0), sigmaX=f / 2.0)
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)

    def _solidify(self, m: np.ndarray, conf: np.ndarray) -> np.ndarray:
        """Make the inside of the silhouette fully opaque, keeping the soft edge.

        The model is often only half-sure about the middle of a person (flat hair,
        dark clothes), which would leave you partly visible when faded out and
        makes clones look hollow. Holes enclosed by the silhouette are filled
        only where the model had some confidence, so real background (e.g. the gap
        between an arm and your body) stays background.
        """
        binary = (m > 0.5).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return m
        filled = np.zeros_like(binary)
        cv2.drawContours(filled, contours, -1, 1, thickness=-1)
        holes = (filled == 1) & (binary == 0) & (conf > float(self.cfg.get("hole_fill_confidence", 0.15)))
        binary[holes] = 1
        core = cv2.erode(binary, np.ones((3, 3), np.uint8)).astype(np.float32)
        return np.maximum(m, core)

    def reset(self) -> None:
        self._prev = None

    def close(self) -> None:
        self._seg.close()
