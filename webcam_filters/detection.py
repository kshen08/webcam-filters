"""Per-frame detection results handed to gestures (and recorded as samples)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


@dataclass
class Hand:
    """One detected hand.

    ``landmarks`` are MediaPipe's normalized image coords, shape (21, 3):
    x in [0, 1] of width, y in [0, 1] of height (y grows downward), z relative depth.
    """

    landmarks: np.ndarray
    handedness: str = ""
    score: float = 0.0

    def points(self, aspect: float) -> np.ndarray:
        """2-D points in isotropic units (x scaled by width/height), shape (21, 2)."""
        pts = self.landmarks[:, :2].astype(np.float32).copy()
        pts[:, 0] *= aspect
        return pts

    def to_json(self) -> dict:
        return {
            "landmarks": np.round(self.landmarks, 5).tolist(),
            "handedness": self.handedness,
            "score": round(float(self.score), 4),
        }

    @classmethod
    def from_json(cls, d: dict) -> "Hand":
        return cls(np.asarray(d["landmarks"], dtype=np.float32), d.get("handedness", ""), d.get("score", 0.0))


@dataclass
class DetectionResults:
    """Everything detectors found in the current frame."""

    frame_width: int
    frame_height: int
    timestamp: float = 0.0
    hands: list[Hand] = field(default_factory=list)

    @property
    def aspect(self) -> float:
        return self.frame_width / max(1, self.frame_height)
