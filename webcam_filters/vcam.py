"""Virtual camera output via pyvirtualcam, with automatic retry.

Output resolution: some virtual camera devices advertise a single fixed format.
The OBS Camera Extension on macOS only advertises 1920x1080. Lenient apps
(Zoom) accept frames of any size, but strict ones (FaceTime) need frames that
match the advertised format. Unless ``virtual_camera.width/height`` are set
explicitly, we ask macOS which size the device advertises and scale every
frame to it just before sending.
"""

from __future__ import annotations

import sys
import time

import cv2
import numpy as np


def advertised_size(device_name: str = "OBS Virtual Camera") -> tuple[int, int] | None:
    """The (width, height) a macOS virtual camera advertises, if it has exactly one size."""
    if sys.platform != "darwin":
        return None
    try:
        import AVFoundation as AV
        import CoreMedia as CM
    except ImportError:
        return None
    for dev in AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeVideo):
        if device_name.lower() not in str(dev.localizedName()).lower():
            continue
        sizes = {
            (d.width, d.height)
            for d in (CM.CMVideoFormatDescriptionGetDimensions(f.formatDescription()) for f in dev.formats())
        }
        if len(sizes) == 1:
            return sizes.pop()
    return None


class VirtualCamOutput:
    def __init__(self, width: int, height: int, fps: int, cfg: dict):
        # width/height: the pipeline's frame size; the output size may differ.
        self.width, self.height, self.fps = width, height, fps
        self.out_size = (width, height)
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

    @property
    def size_text(self) -> str:
        return f"{self.out_size[0]}x{self.out_size[1]}" if self.cam else ""

    def _choose_out_size(self) -> tuple[int, int]:
        w, h = self.cfg.get("width"), self.cfg.get("height")
        if w and h:
            return int(w), int(h)
        if self.cfg.get("backend") in (None, "obs"):
            size = advertised_size()
            if size:
                return size
        return self.width, self.height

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
            self.out_size = self._choose_out_size()
            self.cam = pyvirtualcam.Camera(self.out_size[0], self.out_size[1], self.fps, **kwargs)
            self.error = ""
            scaled = "" if self.out_size == (self.width, self.height) else f" (scaled from {self.width}x{self.height})"
            print(f"[vcam] started: {self.cam.device} ({self.cam.backend}) "
                  f"{self.out_size[0]}x{self.out_size[1]}@{self.fps}{scaled}")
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
        w, h = self.out_size
        if frame_bgr.shape[1] != w or frame_bgr.shape[0] != h:
            frame_bgr = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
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
