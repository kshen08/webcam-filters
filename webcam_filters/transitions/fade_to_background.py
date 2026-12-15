"""Fade the person into the clean background plate."""

from __future__ import annotations

import cv2
import numpy as np

from webcam_filters.transitions import Transition, register_transition


@register_transition
class FadeToBackground(Transition):
    name = "fade_to_background"
    display_name = "Fade to background"

    def apply(self, frame, mask, background, progress):
        if background is None:
            return frame
        # Per-pixel weight of the background plate: only where the person is,
        # scaled by how far through the fade we are.
        alpha = mask * np.float32(progress)
        return cv2.blendLinear(background, frame, alpha, 1.0 - alpha)
