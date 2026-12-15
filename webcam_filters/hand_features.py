"""Reusable geometric features over MediaPipe hand landmarks.

All functions take points from ``Hand.points(aspect)``: isotropic 2-D image
coordinates where y grows downward. Lengths are normalised by ``hand_size``
(wrist -> middle-finger MCP), so they don't depend on distance to the camera.
"""

from __future__ import annotations

import numpy as np

from webcam_filters.detection import (
    INDEX_DIP, INDEX_MCP, INDEX_PIP, INDEX_TIP, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP,
    PINKY_MCP, PINKY_PIP, PINKY_TIP, RING_MCP, RING_PIP, RING_TIP, THUMB_IP,
    THUMB_MCP, THUMB_TIP, WRIST,
)

FINGERS = {
    "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP - 1, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_TIP - 1, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_TIP - 1, PINKY_TIP),
}


def ramp(x: float, lo: float, hi: float) -> float:
    """0 below lo, 1 above hi, linear in between (soft threshold)."""
    if hi == lo:
        return float(x >= hi)
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def ramp_down(x: float, lo: float, hi: float) -> float:
    """1 below lo, 0 above hi."""
    return 1.0 - ramp(x, lo, hi)


def hand_size(p: np.ndarray) -> float:
    return float(np.linalg.norm(p[MIDDLE_MCP] - p[WRIST])) + 1e-6


def up_cos(p: np.ndarray, a: int, b: int) -> float:
    """Cosine between the vector a->b and straight up (1 = pointing up)."""
    v = p[b] - p[a]
    n = float(np.linalg.norm(v))
    return float(-v[1] / n) if n > 1e-6 else 0.0


def extension(p: np.ndarray, a: int, b: int) -> float:
    """Length a->b relative to hand size."""
    return float(np.linalg.norm(p[b] - p[a])) / hand_size(p)


def straightness(p: np.ndarray, chain: tuple[int, ...]) -> float:
    """Chord / path length along a joint chain (1 = perfectly straight)."""
    path = sum(float(np.linalg.norm(p[chain[i + 1]] - p[chain[i]])) for i in range(len(chain) - 1))
    return float(np.linalg.norm(p[chain[-1]] - p[chain[0]])) / (path + 1e-6)


def finger_up_score(p: np.ndarray, finger: str, cos_rng, ext_rng) -> float:
    mcp, pip_, dip, tip = FINGERS[finger]
    s = ramp(up_cos(p, mcp, tip), *cos_rng) * ramp(extension(p, mcp, tip), *ext_rng)
    return s * ramp(straightness(p, (mcp, pip_, dip, tip)), 0.75, 0.9)


def thumb_up_score(p: np.ndarray, cos_rng, ext_rng) -> float:
    return ramp(up_cos(p, THUMB_MCP, THUMB_TIP), *cos_rng) * ramp(extension(p, THUMB_MCP, THUMB_TIP), *ext_rng)


def normalized_landmarks(p: np.ndarray) -> np.ndarray:
    """Landmarks relative to the wrist, scaled by hand size, flattened (42,)."""
    return ((p - p[WRIST]) / hand_size(p)).reshape(-1)
