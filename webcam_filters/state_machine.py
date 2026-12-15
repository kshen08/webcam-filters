"""Gesture debouncing and the visible/fading/invisible state machine."""

from __future__ import annotations

from webcam_filters.easing import ease


class GestureDebouncer:
    """Turns a noisy per-frame confidence into a stable on/off signal.

    * EMA smoothing of the confidence,
    * hysteresis: switch on above ``on_threshold``, off below ``off_threshold``,
    * timing: must stay above for ``hold_s`` to turn on and below for
      ``release_s`` to turn off.
    """

    def __init__(self, cfg: dict):
        self.configure(cfg)
        self.reset()

    def configure(self, cfg: dict) -> None:
        self.smoothing = float(cfg["score_smoothing"])
        self.on_threshold = float(cfg["on_threshold"])
        self.off_threshold = float(cfg["off_threshold"])
        self.hold_s = float(cfg["hold_s"])
        self.release_s = float(cfg["release_s"])

    def reset(self) -> None:
        self.ema = 0.0
        self.active = False
        self._above_since: float | None = None
        self._below_since: float | None = None
        self.hold_progress = 0.0

    def update(self, confidence: float, now: float) -> bool:
        self.ema = self.smoothing * self.ema + (1.0 - self.smoothing) * confidence
        if not self.active:
            if self.ema >= self.on_threshold:
                if self._above_since is None:
                    self._above_since = now
                self.hold_progress = min(1.0, (now - self._above_since) / max(1e-3, self.hold_s))
                if now - self._above_since >= self.hold_s:
                    self.active = True
                    self._below_since = None
            else:
                self._above_since = None
                self.hold_progress = 0.0
        else:
            if self.ema < self.off_threshold:
                if self._below_since is None:
                    self._below_since = now
                if now - self._below_since >= self.release_s:
                    self.active = False
                    self._above_since = None
                    self.hold_progress = 0.0
            else:
                self._below_since = None
        return self.active


class EffectController:
    """States: visible -> fading_out -> invisible -> fading_in -> visible.

    trigger_mode "toggle": each new gesture activation flips the target.
    trigger_mode "hold":   invisible only while the gesture is held.
    ``force()`` (hotkey) toggles the effect manually; ``reset()`` returns to visible.
    """

    VISIBLE, FADING_OUT, INVISIBLE, FADING_IN = "visible", "fading out", "invisible", "fading in"

    def __init__(self, duration_s: float = 1.5, easing: str = "ease_in_out_cubic", mode: str = "toggle"):
        self.duration_s = duration_s
        self.easing = easing
        self.mode = mode
        self.t = 0.0  # linear progress, 0 = visible, 1 = invisible
        self._dir = 0
        self._toggled = False
        self._held = False
        self._forced = False
        self._prev_gesture = False
        self._last_now: float | None = None

    def set_mode(self, mode: str) -> None:
        if mode != self.mode:
            self.mode = mode
            self._toggled = self._held = False

    def on_gesture(self, active: bool) -> None:
        if self.mode == "toggle":
            if active and not self._prev_gesture:
                self._toggled = not self._toggled
                self._forced = False
        else:
            self._held = active
        self._prev_gesture = active

    def force(self) -> None:
        """Manually flip the effect (for testing)."""
        currently_invisible = self.target
        self._toggled = False
        self._forced = not currently_invisible

    def reset(self) -> None:
        self._toggled = self._forced = False

    def reset_all(self) -> None:
        self.reset()
        self._held = self._prev_gesture = False
        self.t = 0.0
        self._dir = 0
        self._last_now = None

    @property
    def target(self) -> bool:
        gesture = self._toggled if self.mode == "toggle" else self._held
        return self._forced or gesture

    def update(self, now: float) -> float:
        dt = 0.0 if self._last_now is None else min(0.25, now - self._last_now)
        self._last_now = now
        step = dt / max(1e-3, self.duration_s)
        goal = 1.0 if self.target else 0.0
        if self.t < goal:
            self.t = min(goal, self.t + step)
            self._dir = 1
        elif self.t > goal:
            self.t = max(goal, self.t - step)
            self._dir = -1
        else:
            self._dir = 0
        return self.progress

    @property
    def progress(self) -> float:
        return ease(self.easing, self.t)

    @property
    def state(self) -> str:
        if self._dir > 0:
            return self.FADING_OUT
        if self._dir < 0:
            return self.FADING_IN
        return self.INVISIBLE if self.t >= 1.0 else self.VISIBLE
