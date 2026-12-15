"""Virtual camera output via pyvirtualcam, with automatic retry."""

from __future__ import annotations

import time

import numpy as np


class VirtualCamOutput:
    def __init__(self, width: int, height: int, fps: int, cfg: dict):
        self.width, self.height, self.fps = width, height, fps
        self.cfg = cfg
        self.cam = None
        self.error: str = ""
        self._next_try = 0.0

    @property
    def running(self) -> bool:
        return self.cam is not None

    @property
    def device(self) -> str:
        return getattr(self.cam, "device", "") if self.cam else ""

    def _try_open(self) -> None:
        if not self.cfg.get("enabled", True):
            self.error = "disabled in config"
            return
        now = time.monotonic()
        if now < self._next_try:
            return
        self._next_try = now + float(self.cfg.get("retry_interval_s", 5.0))
        try:
            import pyvirtualcam
            kwargs = {"fmt": pyvirtualcam.PixelFormat.BGR}
            if self.cfg.get("backend"):
                kwargs["backend"] = self.cfg["backend"]
            if self.cfg.get("device"):
                kwargs["device"] = self.cfg["device"]
            self.cam = pyvirtualcam.Camera(self.width, self.height, self.fps, **kwargs)
            self.error = ""
            print(f"[vcam] started: {self.cam.device} ({self.cam.backend}) {self.width}x{self.height}@{self.fps}")
        except Exception as exc:
            if str(exc) != self.error:
                print(f"[vcam] not available: {exc}")
            self.error = str(exc)
            self.cam = None

    def send(self, frame_bgr: np.ndarray) -> None:
        if self.cam is None:
            self._try_open()
            if self.cam is None:
                return
        try:
            self.cam.send(frame_bgr)
        except Exception as exc:
            print(f"[vcam] send failed, will retry: {exc}")
            self.error = str(exc)
            self.close()

    def close(self) -> None:
        if self.cam is not None:
            try:
                self.cam.close()
            except Exception:
                pass
        self.cam = None
