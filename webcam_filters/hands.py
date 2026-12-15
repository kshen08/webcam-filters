"""MediaPipe hand landmark tracking."""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from webcam_filters.config import resolve_path
from webcam_filters.detection import Hand
from webcam_filters.models import ensure_model


class HandTracker:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        path = ensure_model(resolve_path(cfg["model_path"]))
        self._lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=int(cfg["num_hands"]),
            min_hand_detection_confidence=float(cfg["min_detection_confidence"]),
            min_hand_presence_confidence=float(cfg["min_presence_confidence"]),
            min_tracking_confidence=float(cfg["min_tracking_confidence"]),
        ))
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, ts_ms: int) -> list[Hand]:
        h, w = frame_bgr.shape[:2]
        sw = min(w, int(self.cfg["input_width"]))
        sh = max(1, round(sw * h / w))
        small = cv2.cvtColor(cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        ts_ms = max(ts_ms, self._last_ts + 1)
        self._last_ts = ts_ms
        res = self._lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)), ts_ms)
        hands = []
        for i, lms in enumerate(res.hand_landmarks):
            arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            label, score = "", 0.0
            if i < len(res.handedness) and res.handedness[i]:
                cat = res.handedness[i][0]
                label, score = cat.category_name or "", float(cat.score or 0.0)
            hands.append(Hand(arr, label, score))
        return hands

    def close(self) -> None:
        self._lm.close()
