"""Transition plugins. Every module in this package is auto-imported."""

from webcam_filters.registry import Registry, autoload
from webcam_filters.transitions.base import Transition

TRANSITIONS: Registry[Transition] = Registry("transition")
register_transition = TRANSITIONS.register

autoload(__name__, __path__)

__all__ = ["TRANSITIONS", "Transition", "register_transition"]
