"""Base interface for transitions."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Transition(ABC):
    """A visual effect driven by a progress value.

    Subclasses set ``name`` (stable id stored in config) and ``display_name``
    (shown in the control panel), and implement :meth:`apply`.

    ``progress`` is already eased: 0.0 means "fully visible / no effect" and
    1.0 means "effect fully applied". The pipeline only calls ``apply`` when
    ``progress > 0``; at 0 the live frame is passed through untouched.
    """

    name: str = ""
    display_name: str = ""
    #: Set to False if the effect doesn't need a calibrated background plate.
    requires_background: bool = True
    #: Optional friendlier names for the generic states shown in the control panel,
    #: e.g. {"invisible": "cloned"}. Keys: visible, fading out, invisible, fading in.
    state_labels: dict[str, str] = {}

    def __init__(self, options: dict | None = None):
        # Per-transition options from config["transitions"][name].
        self.options = options or {}

    @abstractmethod
    def apply(
        self,
        frame: np.ndarray,
        mask: np.ndarray,
        background: np.ndarray | None,
        progress: float,
    ) -> np.ndarray:
        """Return the output frame.

        frame:      live BGR uint8 image, shape (H, W, 3)
        mask:       person mask, float32 (H, W) in [0, 1], already feathered
        background: clean background plate, BGR uint8 (H, W, 3), or None
        progress:   eased effect amount in [0, 1]
        """
