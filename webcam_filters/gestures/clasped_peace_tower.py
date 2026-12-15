""""Clasped Peace Tower": hands clasped, both index fingers and both thumbs up.

Clasped hands occlude each other, so MediaPipe may report two hands, one
merged hand, or nothing. The rule-based detector scores whatever it gets:

* per hand: index finger extended & pointing up, thumb extended & pointing up,
  and (softly weighted, because interlocked fingers are often mis-tracked)
  middle/ring/pinky *not* pointing up;
* with two hands: wrists close together and index tips close together;
* with one hand: optionally accepted with a penalty (``allow_single_hand``).

Set ``"method": "classifier"`` to use a model trained on your own recorded
samples instead (see ``tools/train_gesture_classifier.py``); it falls back to
the rules if no trained model exists.
"""

from __future__ import annotations

import math

import numpy as np

from webcam_filters.config import resolve_path
from webcam_filters.detection import INDEX_TIP, WRIST, DetectionResults, Hand
from webcam_filters.gestures import Gesture, GestureReading, register_gesture
from webcam_filters.hand_features import (
    finger_up_score, hand_size, normalized_landmarks, ramp_down, thumb_up_score,
)

DEFAULTS = {
    "method": "rules",
    "classifier_path": "models/gesture_classifier.json",
    "allow_single_hand": True,
    "single_hand_penalty": 0.85,
    "index_up_cos": [0.6, 0.85],
    "index_extension": [0.45, 0.65],
    "thumb_up_cos": [0.45, 0.75],
    "thumb_extension": [0.3, 0.45],
    "curled_weight": 0.5,
    "max_wrist_distance": [1.0, 1.9],
    "max_index_tip_distance": [0.5, 1.1],
}


def score_hand(p: np.ndarray, o: dict) -> dict:
    index = finger_up_score(p, "index", o["index_up_cos"], o["index_extension"])
    thumb = thumb_up_score(p, o["thumb_up_cos"], o["thumb_extension"])
    others_up = [finger_up_score(p, f, (0.5, 0.8), (0.5, 0.7)) for f in ("middle", "ring", "pinky")]
    curled = 1.0 - float(np.mean(others_up))
    w = o["curled_weight"]
    total = index * thumb * (1.0 - w * (1.0 - curled))
    return {"index": index, "thumb": thumb, "curled": curled, "score": total}


def score_pair(p1: np.ndarray, p2: np.ndarray, o: dict) -> dict:
    size = 0.5 * (hand_size(p1) + hand_size(p2))
    wrist_d = float(np.linalg.norm(p1[WRIST] - p2[WRIST])) / size
    tip_d = float(np.linalg.norm(p1[INDEX_TIP] - p2[INDEX_TIP])) / size
    close = ramp_down(wrist_d, *o["max_wrist_distance"]) * ramp_down(tip_d, *o["max_index_tip_distance"])
    return {"wrist_d": wrist_d, "tip_d": tip_d, "close": close}


def rule_evaluate(results: DetectionResults, o: dict) -> tuple[float, dict]:
    """Rule-based confidence in [0, 1] plus debug info."""
    hands = sorted(results.hands, key=lambda h: float(h.landmarks[WRIST, 0]))
    pts = [h.points(results.aspect) for h in hands[:2]]
    info: dict = {"hands": len(hands)}
    if not pts:
        return 0.0, info
    per = [score_hand(p, o) for p in pts]
    info["per_hand"] = per
    if len(pts) == 2:
        pair = score_pair(pts[0], pts[1], o)
        info["pair"] = pair
        two = math.sqrt(per[0]["score"] * per[1]["score"]) * pair["close"]
        # Two detections that aren't a clasped pair may still contain one
        # merged-looking hand doing the pose.
        best_single = max(h["score"] for h in per) * o["single_hand_penalty"] if o["allow_single_hand"] else 0.0
        return max(two, best_single * pair["close"]), info
    if o["allow_single_hand"]:
        return per[0]["score"] * o["single_hand_penalty"], info
    return 0.0, info


def feature_vector(results: DetectionResults, o: dict) -> np.ndarray:
    """Fixed-length features for the learned classifier (0, 1 or 2 hands)."""
    hands = sorted(results.hands, key=lambda h: float(h.landmarks[WRIST, 0]))[:2]
    pts = [h.points(results.aspect) for h in hands]
    feats: list[np.ndarray] = []
    for i in range(2):
        if i < len(pts):
            s = score_hand(pts[i], o)
            feats.append(np.concatenate([[1.0, s["index"], s["thumb"], s["curled"]], normalized_landmarks(pts[i])]))
        else:
            feats.append(np.zeros(4 + 42))
    if len(pts) == 2:
        pr = score_pair(pts[0], pts[1], o)
        pair = [1.0, min(pr["wrist_d"], 5.0), min(pr["tip_d"], 5.0), pr["close"]]
    else:
        pair = [0.0, 0.0, 0.0, 0.0]
    rule, _ = rule_evaluate(results, o)
    return np.concatenate(feats + [np.asarray(pair + [rule])])


@register_gesture
class ClaspedPeaceTower(Gesture):
    name = "clasped_peace_tower"
    display_name = "Clasped Peace Tower"

    def __init__(self, options: dict | None = None):
        super().__init__({**DEFAULTS, **(options or {})})
        self.model = None
        if self.options["method"] == "classifier":
            path = resolve_path(self.options["classifier_path"])
            if path.exists():
                from webcam_filters.classifier import LogisticModel
                self.model = LogisticModel.load(path)
                print(f"[gesture] using trained classifier {path}")
            else:
                print(f"[gesture] no classifier at {path}; falling back to rules")

    def evaluate(self, results: DetectionResults) -> GestureReading:
        rule, info = rule_evaluate(results, self.options)
        conf = rule
        if self.model is not None:
            conf = float(self.model.predict_proba(feature_vector(results, self.options))[0])
            info["rule"] = rule
            info["model"] = conf
        return GestureReading(held=conf >= 0.5, confidence=conf, info=info)
