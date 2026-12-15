"""Base interface for trigger gestures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from webcam_filters.detection import DetectionResults


@dataclass
class GestureReading:
    """Raw, per-frame gesture result (before debouncing).

    held:       does this frame look like the gesture?
    confidence: 0..1 score; the debouncer applies hysteresis on this value
    info:       free-form details shown in the debug overlay / console
    """

    held: bool
    confidence: float
    info: dict = field(default_factory=dict)


class Gesture(ABC):
    """A trigger gesture.

    Subclasses set ``name`` (stable id stored in config) and ``display_name``
    (shown in the control panel), and implement :meth:`evaluate`. The pipeline
    debounces the result, so ``evaluate`` should just judge the current frame.
    """

    name: str = ""
    display_name: str = ""
    #: Which detectors this gesture needs. Currently only "hands" exists.
    requires: frozenset[str] = frozenset({"hands"})

    def __init__(self, options: dict | None = None):
        # Per-gesture options from config["gestures"][name].
        self.options = options or {}

    @abstractmethod
    def evaluate(self, results: DetectionResults) -> GestureReading:
        """Judge whether the gesture is held in this frame."""
