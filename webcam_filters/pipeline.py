"""The video pipeline: capture -> detect -> effect -> virtual camera.

Runs in its own thread so the control panel never blocks frames. The UI talks to
it through :meth:`Pipeline.update_settings`, :meth:`Pipeline.command`, and reads
:meth:`Pipeline.snapshot` for the latest preview frame + status.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from webcam_filters.camera_permission import ensure_camera_permission
from webcam_filters.background import BackgroundCalibrator, load_plate
from webcam_filters.config import Config, resolve_path
from webcam_filters.detection import DetectionResults
from webcam_filters.gestures import GESTURES, Gesture, GestureReading
from webcam_filters.overlay import (
    describe_reading, draw_banner, draw_landmarks, draw_mask_outline, draw_text_block,
)
from webcam_filters.recorder import SampleRecorder
from webcam_filters.state_machine import EffectController, GestureDebouncer
from webcam_filters.transitions import TRANSITIONS, Transition
from webcam_filters.vcam import VirtualCamOutput

# Settings the control panel can change live.
LIVE_SETTINGS = {
    "enabled": "ui.enabled",
    "active_transition": "ui.active_transition",
    "active_gesture": "ui.active_gesture",
    "trigger_mode": "ui.trigger_mode",
    "debug_overlay": "ui.debug_overlay",
    "mirror_preview": "ui.mirror_preview",
    "duration_s": "transition.duration_s",
    "easing": "transition.easing",
}


class FrameGrabber(threading.Thread):
    """Reads the webcam continuously so the pipeline always gets the newest frame."""

    def __init__(self, index: int, width: int, height: int, fps: int):
        super().__init__(daemon=True, name="FrameGrabber")
        self.index, self.width, self.height, self.fps = index, width, height, fps
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._stop_event = threading.Event()
        self.error = ""
        self.cap: cv2.VideoCapture | None = None

    def _open(self) -> bool:
        ok, msg = ensure_camera_permission()
        if not ok:
            if msg != self.error:
                print(f"[camera] {msg}")
            self.error = msg
            return False
        cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            cap.release()
            self.error = (f"Cannot open camera index {self.index}. Is another app using it, "
                          f"or is the index wrong? (set camera.index in config.json or use --camera N)")
            print(f"[camera] {self.error}")
            return False
        print(f"[camera] opened camera index {self.index}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap = cap
        self.error = ""
        return True

    def run(self) -> None:
        fails = 0
        while not self._stop_event.is_set():
            if self.cap is None and not self._open():
                self._stop_event.wait(2.0)
                continue
            ok, frame = self.cap.read()
            if not ok or frame is None:
                fails += 1
                if fails > 30:
                    self.error = "Camera stopped delivering frames; reopening..."
                    self.cap.release()
                    self.cap = None
                    fails = 0
                else:
                    self._stop_event.wait(0.01)
                continue
            fails = 0
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def wait_new(self, last_seq: int, timeout: float) -> tuple[np.ndarray | None, int]:
        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq or self._stop_event.is_set(), timeout=timeout)
            if self._seq == last_seq:
                return None, last_seq
            return self._frame, self._seq

    def stop(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()


@dataclass
class Snapshot:
    preview_rgb: np.ndarray | None = None
    status: dict = field(default_factory=dict)
    seq: int = 0  # increments with every published frame


class Pipeline(threading.Thread):
    def __init__(self, config: Config):
        super().__init__(daemon=True, name="Pipeline")
        self.config = config
        cam = config.section("camera")
        self.width, self.height, self.fps = int(cam["width"]), int(cam["height"]), int(cam["fps"])
        self.settings = {k: config.get(path) for k, path in LIVE_SETTINGS.items()}
        self._settings_lock = threading.Lock()
        self._pending: dict = {}
        self._commands: queue.Queue[str] = queue.Queue()
        self._stop_event = threading.Event()
        self._snap_lock = threading.Lock()
        self._snapshot = Snapshot()
        self.fatal_error = ""

    # ---- API used by the UI thread -------------------------------------------------
    def update_settings(self, **kwargs) -> None:
        with self._settings_lock:
            self._pending.update(kwargs)

    def command(self, name: str) -> None:
        """calibrate | force | reset | record_gesture | record_not_gesture"""
        self._commands.put(name)

    def snapshot(self) -> Snapshot:
        with self._snap_lock:
            return self._snapshot

    def stop(self) -> None:
        self._stop_event.set()

    # ---- pipeline thread ------------------------------------------------------------
    def run(self) -> None:
        try:
            self._run()
        except Exception as exc:  # surface crashes in the UI instead of dying silently
            import traceback
            traceback.print_exc()
            self.fatal_error = f"Pipeline crashed: {exc}"
            self._publish(None, {"error": self.fatal_error})

    def _run(self) -> None:
        from webcam_filters.hands import HandTracker
        from webcam_filters.segmentation import PersonSegmenter

        cfg = self.config
        self.segmenter = PersonSegmenter(cfg.section("segmentation"))
        self.hand_tracker = HandTracker(cfg.section("hands"))
        cal = cfg.section("calibration")
        self.calibrator = BackgroundCalibrator(float(cal["countdown_s"]), float(cal["capture_s"]), resolve_path(cal["save_path"]))
        self.background = load_plate(resolve_path(cal["save_path"]), (self.width, self.height))
        if self.background is not None:
            print(f"[calibration] loaded background plate from {cal['save_path']}")
        self.recorder = SampleRecorder(resolve_path(cfg.get("recording.samples_dir", "samples")))
        self.debouncer = GestureDebouncer(cfg.section("gesture_debounce"))
        s = self.settings
        self.controller = EffectController(float(s["duration_s"]), s["easing"], s["trigger_mode"])
        self.transition: Transition | None = None
        self.gesture: Gesture | None = None
        self._load_plugins()
        self.vcam = VirtualCamOutput(self.width, self.height, self.fps, cfg.section("virtual_camera"))
        grabber = FrameGrabber(int(cfg.get("camera.index", 0)), self.width, self.height, self.fps)
        grabber.start()

        t_start = time.monotonic()
        last_seq = 0
        fps_ema = 0.0
        proc_ms = 0.0
        last_frame_t = None
        last_debug_print = 0.0
        reading = GestureReading(False, 0.0, {})
        placeholder = np.zeros((self.height, self.width, 3), np.uint8)

        try:
            while not self._stop_event.is_set():
                frame, last_seq = grabber.wait_new(last_seq, timeout=0.5)
                now = time.monotonic()
                self._apply_pending_settings()
                if frame is None:
                    # No camera: keep the virtual camera alive with a placeholder.
                    img = placeholder.copy()
                    draw_banner(img, grabber.error or "Waiting for camera...")
                    self.vcam.send(img)
                    self._publish(self._make_preview(img, None, None), self._status(fps_ema, grabber.error or "Waiting for camera..."))
                    continue
                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)

                if last_frame_t is not None:
                    inst = 1.0 / max(1e-3, now - last_frame_t)
                    fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst
                last_frame_t = now
                ts_ms = int((now - t_start) * 1000)

                self._handle_commands(now)
                enabled = bool(self.settings["enabled"])
                out = frame
                results: DetectionResults | None = None

                if self.calibrator.active:
                    plate = self.calibrator.update(frame, now)
                    if plate is not None:
                        self.background = plate
                        print("[calibration] background plate captured")
                elif enabled:
                    mask = self.segmenter.process(frame, ts_ms)
                    need_hands = (self.gesture is not None and "hands" in self.gesture.requires) or self.recorder.active
                    results = DetectionResults(self.width, self.height, now - t_start)
                    if need_hands:
                        results.hands = self.hand_tracker.process(frame, ts_ms)
                    if self.recorder.active:
                        self.recorder.write(results)
                    if self.gesture is not None:
                        reading = self.gesture.evaluate(results)
                    active = self.debouncer.update(reading.confidence, now)
                    self.controller.on_gesture(active)
                    progress = self.controller.update(now)
                    tr = self.transition
                    if tr is not None and progress > 0 and (self.background is not None or not tr.requires_background):
                        out = tr.apply(frame, mask, self.background, progress)
                else:
                    self.controller.reset_all()
                    self.debouncer.reset()

                proc_ms = 0.9 * proc_ms + 0.1 * (time.monotonic() - now) * 1000
                self.vcam.send(out)

                debug = bool(self.settings["debug_overlay"]) and enabled and not self.calibrator.active
                if debug and now - last_debug_print >= float(self.config.get("ui.debug_print_interval_s", 0.5)):
                    last_debug_print = now
                    print(self._debug_line(reading))
                msg = self.calibrator.message(now) if self.calibrator.active else ""
                self._publish(
                    self._make_preview(out, results if debug else None, reading if debug else None, banner=msg),
                    self._status(fps_ema, "", proc_ms),
                )
        finally:
            grabber.stop()
            grabber.join(timeout=2.0)
            self.recorder.stop()
            self.vcam.close()
            self.segmenter.close()
            self.hand_tracker.close()
            print("[pipeline] stopped; camera and virtual camera released")

    # ---- helpers ----------------------------------------------------------------------
    def _load_plugins(self) -> None:
        tname, gname = self.settings["active_transition"], self.settings["active_gesture"]
        if self.transition is None or self.transition.name != tname:
            if tname not in TRANSITIONS:
                print(f"[pipeline] unknown transition {tname!r}; using first available")
                tname = TRANSITIONS.names()[0]
            self.transition = TRANSITIONS.get(tname)(self.config.get(f"transitions.{tname}", {}))
        if self.gesture is None or self.gesture.name != gname:
            if gname not in GESTURES:
                print(f"[pipeline] unknown gesture {gname!r}; using first available")
                gname = GESTURES.names()[0]
            self.gesture = GESTURES.get(gname)(self.config.get(f"gestures.{gname}", {}))
            self.debouncer.reset()

    def _apply_pending_settings(self) -> None:
        with self._settings_lock:
            pending, self._pending = self._pending, {}
        if not pending:
            return
        self.settings.update(pending)
        s = self.settings
        self.controller.duration_s = float(s["duration_s"])
        self.controller.easing = s["easing"]
        self.controller.set_mode(s["trigger_mode"])
        if "active_transition" in pending or "active_gesture" in pending:
            self._load_plugins()
        if "enabled" in pending and s["enabled"]:
            self.segmenter.reset()

    def _handle_commands(self, now: float) -> None:
        while True:
            try:
                cmd = self._commands.get_nowait()
            except queue.Empty:
                return
            if cmd == "calibrate":
                self.recorder.stop()
                self.controller.reset_all()
                self.calibrator.start(now)
            elif cmd == "cancel_calibration":
                self.calibrator.cancel()
            elif cmd == "force":
                self.controller.force()
            elif cmd == "reset":
                self.controller.reset()
            elif cmd == "record_gesture":
                self.recorder.toggle("gesture")
            elif cmd == "record_not_gesture":
                self.recorder.toggle("not_gesture")

    def _make_preview(self, img, results, reading, banner: str = "") -> np.ndarray:
        pw = int(self.config.get("ui.preview_width", 640))
        ph = round(pw * img.shape[0] / img.shape[1])
        prev = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA)
        if results is not None:
            draw_mask_outline(prev, self.segmenter.small_mask)
            draw_landmarks(prev, results)
        if self.settings["mirror_preview"]:
            prev = cv2.flip(prev, 1)
        if reading is not None:
            d = self.debouncer
            lines = describe_reading(reading.info)
            lines.append(f"confidence={reading.confidence:.2f} smoothed={d.ema:.2f} "
                         f"(on>={d.on_threshold:.2f}, off<{d.off_threshold:.2f})")
            lines.append(f"hold={d.hold_progress * 100:3.0f}%  gesture={'ACTIVE' if d.active else 'off'}  "
                         f"state={self.controller.state}")
            if self.background is None:
                lines.append("NO BACKGROUND PLATE - press C to calibrate")
            draw_text_block(prev, lines)
        if self.recorder.active:
            draw_text_block(prev, [f"REC {self.recorder.label}: {self.recorder.count} frames"], origin=(8, ph - 34))
        if banner:
            draw_banner(prev, banner)
        return cv2.cvtColor(prev, cv2.COLOR_BGR2RGB)

    def _debug_line(self, reading: GestureReading) -> str:
        info = reading.info
        parts = [f"hands={info.get('hands', 0)}"]
        for i, h in enumerate(info.get("per_hand", [])):
            parts.append(f"h{i}[idx={h['index']:.2f} th={h['thumb']:.2f} curl={h['curled']:.2f}]")
        if "pair" in info:
            p = info["pair"]
            parts.append(f"pair[wd={p['wrist_d']:.2f} td={p['tip_d']:.2f}]")
        parts.append(f"conf={reading.confidence:.2f} ema={self.debouncer.ema:.2f}")
        parts.append(f"gesture={'ON' if self.debouncer.active else 'off'} state={self.controller.state}")
        return "[debug] " + " ".join(parts)

    def _status(self, fps: float, error: str, proc_ms: float = 0.0) -> dict:
        return {
            "state": self.controller.state if self.settings["enabled"] else "off (pass-through)",
            "state_label": (self.transition.state_labels.get(self.controller.state, self.controller.state)
                            if self.settings["enabled"] and self.transition else ""),
            "progress": self.controller.progress,
            "has_background": self.background is not None,
            "calibrating": self.calibrator.active,
            "vcam_running": self.vcam.running,
            "vcam_device": self.vcam.device,
            "vcam_size": self.vcam.size_text,
            "vcam_error": self.vcam.error,
            "fps": fps,
            "proc_ms": proc_ms,
            "gesture_active": self.debouncer.active,
            "gesture_confidence": self.debouncer.ema,
            "recording": self.recorder.label,
            "recording_count": self.recorder.count,
            "error": error,
        }

    def _publish(self, preview: np.ndarray | None, status: dict) -> None:
        with self._snap_lock:
            self._snapshot = Snapshot(preview, status, self._snapshot.seq + 1)
