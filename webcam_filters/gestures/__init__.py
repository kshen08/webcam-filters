"""Gesture plugins. Every module in this package is auto-imported."""

from webcam_filters.registry import Registry, autoload
from webcam_filters.gestures.base import Gesture, GestureReading

GESTURES: Registry[Gesture] = Registry("gesture")
register_gesture = GESTURES.register

autoload(__name__, __path__)

__all__ = ["GESTURES", "Gesture", "GestureReading", "register_gesture"]
