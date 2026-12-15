"""Debug overlay drawing for the preview (never sent to the virtual camera)."""

from __future__ import annotations

import cv2
import numpy as np

from webcam_filters.detection import HAND_CONNECTIONS, DetectionResults

HAND_COLORS = [(80, 220, 255), (255, 160, 60)]


def draw_landmarks(img: np.ndarray, results: DetectionResults) -> None:
    h, w = img.shape[:2]
    for i, hand in enumerate(results.hands):
        col = HAND_COLORS[i % 2]
        pts = [(int(x * w), int(y * h)) for x, y in hand.landmarks[:, :2]]
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, pts[a], pts[b], col, 2, cv2.LINE_AA)
        for j, p in enumerate(pts):
            r = 5 if j in (4, 8) else 3  # emphasise thumb & index tips
            cv2.circle(img, p, r, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, p, r, col, 1, cv2.LINE_AA)


def draw_mask_outline(img: np.ndarray, small_mask: np.ndarray | None) -> None:
    if small_mask is None:
        return
    h, w = img.shape[:2]
    m = cv2.resize((small_mask > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, (90, 255, 90), 1, cv2.LINE_AA)


def draw_text_block(img: np.ndarray, lines: list[str], origin=(8, 8), scale: float = 0.45) -> None:
    if not lines:
        return
    lh = int(22 * scale / 0.5)
    width = max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] for l in lines) + 12
    x, y = origin
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + lh * len(lines) + 8), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, dst=img)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (x + 6, y + lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_banner(img: np.ndarray, text: str) -> None:
    h, w = img.shape[:2]
    scale = max(0.6, w / 900)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = (w - tw) // 2, h // 2
    cv2.rectangle(img, (x - 14, y - th - 14), (x + tw + 14, y + 14), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def describe_reading(info: dict) -> list[str]:
    """Human-readable lines for a GestureReading.info dict."""
    lines = [f"hands detected: {info.get('hands', 0)}"]
    for i, h in enumerate(info.get("per_hand", [])):
        lines.append(f" hand{i}: index_up={h['index']:.2f} thumb_up={h['thumb']:.2f} curled={h['curled']:.2f} -> {h['score']:.2f}")
    if "pair" in info:
        p = info["pair"]
        lines.append(f" pair: wrist_d={p['wrist_d']:.2f} tip_d={p['tip_d']:.2f} close={p['close']:.2f}")
    if "model" in info:
        lines.append(f" rule={info['rule']:.2f} model={info['model']:.2f}")
    return lines
