"""Easing curves mapping linear progress t in [0, 1] to eased progress in [0, 1]."""

from __future__ import annotations

import math
from typing import Callable

EASINGS: dict[str, Callable[[float], float]] = {
    "linear": lambda t: t,
    "ease_in_out_sine": lambda t: 0.5 - 0.5 * math.cos(math.pi * t),
    "ease_in_out_cubic": lambda t: 4 * t**3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2,
    "ease_in_out_quad": lambda t: 2 * t * t if t < 0.5 else 1 - (-2 * t + 2) ** 2 / 2,
    "ease_out_quad": lambda t: 1 - (1 - t) ** 2,
    "smoothstep": lambda t: t * t * (3 - 2 * t),
}


def ease(name: str, t: float) -> float:
    t = min(1.0, max(0.0, t))
    return EASINGS.get(name, EASINGS["ease_in_out_cubic"])(t)
