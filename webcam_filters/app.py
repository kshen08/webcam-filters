"""Control panel + preview window (PySide6). The video pipeline runs in its own thread."""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QMainWindow, QProgressBar, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from webcam_filters.config import Config, USER_CONFIG_PATH
from webcam_filters.easing import EASINGS
from webcam_filters.gestures import GESTURES
from webcam_filters.pipeline import LIVE_SETTINGS, Pipeline
from webcam_filters.transitions import TRANSITIONS

STATE_COLORS = {
    "visible": "#2ecc71",
    "fading out": "#f1c40f",
    "invisible": "#9b59b6",
    "fading in": "#3498db",
}

HOTKEYS = [
    ("E", "Effects on / off"),
    ("C", "Calibrate background"),
    ("D", "Debug overlay"),
    ("F", "Force effect on / off"),
    ("R", "Reset (fade back in)"),
    ("G", "Record 'gesture' samples"),
    ("N", "Record 'not gesture' samples"),
    ("M", "Mirror preview"),
    ("Q / Esc", "Quit"),
]

STYLE = """
QPushButton#master { font-size: 15px; font-weight: 600; padding: 10px; border-radius: 6px;
                     color: white; background: #7f8c8d; border: none; }
QPushButton#master:checked { background: #27ae60; }
QLabel#preview { background: #111; border-radius: 6px; color: #aaa; }
QLabel.dim { color: palette(mid); }
"""


def _dot(color: str) -> str:
    return f'<span style="color:{color}; font-size:16px">&#9679;</span>'


class ControlPanel(QMainWindow):
    def __init__(self, config: Config, pipeline: Pipeline):
        super().__init__()
        self.config = config
        self.pipeline = pipeline
        self.settings = dict(pipeline.settings)  # UI-side copy; the pipeline owns its own
        self._last_preview_seq = -1
        self.setWindowTitle("Webcam Filters")
        self._build()
        self._bind_hotkeys()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh)
        self.timer.start(33)

    # ---- layout -----------------------------------------------------------------------
    def _build(self) -> None:
        root = QWidget()
        layout = QHBoxLayout(root)

        self.preview = QLabel("Starting camera...")
        self.preview.setObjectName("preview")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(480, 270)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.preview, 1)

        panel = QVBoxLayout()
        side = QWidget()
        side.setLayout(panel)
        side.setFixedWidth(320)
        layout.addWidget(side)

        s = self.settings
        self.master = QPushButton()
        self.master.setObjectName("master")
        self.master.setCheckable(True)
        self.master.setChecked(bool(s["enabled"]))
        self.master.toggled.connect(self._on_master)
        self._update_master_text()
        panel.addWidget(self.master)

        # Effect settings
        box = QGroupBox("Effect")
        form = QFormLayout(box)
        self.transition_combo = self._combo(TRANSITIONS.choices(), s["active_transition"], "active_transition")
        self.gesture_combo = self._combo(GESTURES.choices(), s["active_gesture"], "active_gesture")
        self.mode_combo = self._combo([("toggle", "Toggle (gesture flips)"), ("hold", "Hold (while held)")],
                                      s["trigger_mode"], "trigger_mode")
        self.duration = QDoubleSpinBox()
        self.duration.setRange(0.1, 10.0)
        self.duration.setSingleStep(0.1)
        self.duration.setSuffix(" s")
        self.duration.setValue(float(s["duration_s"]))
        self.duration.valueChanged.connect(lambda v: self._set("duration_s", round(v, 2)))
        self.easing_combo = self._combo([(k, k.replace("_", " ")) for k in EASINGS], s["easing"], "easing")
        form.addRow("Transition", self.transition_combo)
        form.addRow("Gesture", self.gesture_combo)
        form.addRow("Trigger", self.mode_combo)
        form.addRow("Duration", self.duration)
        form.addRow("Easing", self.easing_combo)
        panel.addWidget(box)

        # Status
        box = QGroupBox("Status")
        form = QFormLayout(box)
        self.state_label = QLabel()
        self.gesture_bar = QProgressBar()
        self.gesture_bar.setRange(0, 100)
        self.gesture_bar.setTextVisible(False)
        self.gesture_bar.setFixedHeight(10)
        self.bg_label = QLabel()
        self.vcam_label = QLabel()  # kept to one line: wrapped labels overlap rows in QFormLayout
        self.perf_label = QLabel()
        self.msg_label = QLabel()
        self.msg_label.setWordWrap(True)
        form.addRow("State", self.state_label)
        form.addRow("Gesture", self.gesture_bar)
        form.addRow("Background", self.bg_label)
        form.addRow("Virtual cam", self.vcam_label)
        form.addRow("Performance", self.perf_label)
        form.addRow(self.msg_label)
        panel.addWidget(box)

        # Buttons
        self.calib_btn = QPushButton("Recalibrate background  (C)")
        self.calib_btn.clicked.connect(lambda: self.pipeline.command("calibrate"))
        self.debug_btn = QPushButton("Debug overlay  (D)")
        self.debug_btn.setCheckable(True)
        self.debug_btn.setChecked(bool(s["debug_overlay"]))
        self.debug_btn.toggled.connect(lambda v: self._set("debug_overlay", v))
        self.force_btn = QPushButton("Force effect on / off  (F)")
        self.force_btn.clicked.connect(lambda: self.pipeline.command("force"))
        quit_btn = QPushButton("Quit  (Q)")
        quit_btn.clicked.connect(self.close)
        for b in (self.calib_btn, self.debug_btn, self.force_btn, quit_btn):
            b.setFocusPolicy(Qt.NoFocus)
            panel.addWidget(b)

        keys = QLabel("<br>".join(f"<b>{k}</b> &nbsp; {d}" for k, d in HOTKEYS))
        keys.setProperty("class", "dim")
        f = keys.font()
        f.setPointSize(max(9, f.pointSize() - 1))
        keys.setFont(f)
        panel.addWidget(keys)
        panel.addStretch(1)

        self.setCentralWidget(root)
        self.resize(1040, 600)

    def _combo(self, choices: list[tuple[str, str]], current: str, setting: str) -> QComboBox:
        combo = QComboBox()
        for name, label in choices:
            combo.addItem(label, name)
        idx = combo.findData(current)
        combo.setCurrentIndex(max(0, idx))
        combo.currentIndexChanged.connect(lambda _i, c=combo, k=setting: self._set(k, c.currentData()))
        combo.setFocusPolicy(Qt.ClickFocus)
        return combo

    def _bind_hotkeys(self) -> None:
        bindings = {
            "E": self.master.toggle,
            "C": lambda: self.pipeline.command("calibrate"),
            "D": self.debug_btn.toggle,
            "F": lambda: self.pipeline.command("force"),
            "R": lambda: self.pipeline.command("reset"),
            "G": lambda: self.pipeline.command("record_gesture"),
            "N": lambda: self.pipeline.command("record_not_gesture"),
            "M": lambda: self._set("mirror_preview", not self.settings["mirror_preview"]),
            "Q": self.close,
            "Esc": self.close,
        }
        for key, fn in bindings.items():
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.WindowShortcut)
            sc.activated.connect(fn)

    # ---- settings ----------------------------------------------------------------------
    def _set(self, key: str, value) -> None:
        """Apply a setting to the running pipeline immediately and persist it."""
        self.settings[key] = value
        self.pipeline.update_settings(**{key: value})
        self.config.set(LIVE_SETTINGS[key], value)
        try:
            self.config.save()
        except OSError as exc:
            print(f"[config] could not save: {exc}")

    def _on_master(self, checked: bool) -> None:
        self._update_master_text()
        self._set("enabled", checked)

    def _update_master_text(self) -> None:
        self.master.setText("Effects ON  (E)" if self.master.isChecked() else "Effects OFF - pass-through  (E)")

    # ---- refresh -------------------------------------------------------------------------
    def _refresh(self) -> None:
        snap = self.pipeline.snapshot()
        img = snap.preview_rgb
        if img is not None and snap.seq != self._last_preview_seq:
            self._last_preview_seq = snap.seq
            h, w = img.shape[:2]
            qimg = QImage(img.data, w, h, 3 * w, QImage.Format_RGB888)
            pix = QPixmap.fromImage(qimg).scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.preview.setPixmap(pix)

        st = snap.status
        if not st:
            return
        state = st.get("state", "")
        color = STATE_COLORS.get(state, "#7f8c8d")
        prog = st.get("progress", 0.0)
        extra = f" ({prog * 100:.0f}%)" if state in ("fading out", "fading in") else ""
        if st.get("calibrating"):
            state, color, extra = "calibrating", "#e67e22", ""
        label = st.get("state_label") or state
        if st.get("calibrating"):
            label = state
        self.state_label.setText(f"{_dot(color)} {label}{extra}")
        self.gesture_bar.setValue(int(100 * st.get("gesture_confidence", 0.0)))
        self.gesture_bar.setFormat("active" if st.get("gesture_active") else "")
        self.bg_label.setText(f"{_dot('#2ecc71')} captured" if st.get("has_background")
                              else f"{_dot('#e74c3c')} not captured - press C")
        if st.get("vcam_running"):
            self.vcam_label.setText(f"{_dot('#2ecc71')} running · {st.get('vcam_size', '')}")
            self.vcam_label.setToolTip(st.get("vcam_device", ""))
        else:
            self.vcam_label.setText(f"{_dot('#e74c3c')} not running (retrying)")
            self.vcam_label.setToolTip(st.get("vcam_error", ""))
        self.perf_label.setText(f"{st.get('fps', 0):.0f} fps, {st.get('proc_ms', 0):.1f} ms/frame")
        msgs = []
        if st.get("error"):
            msgs.append(f"<span style='color:#e74c3c'>{st['error']}</span>")
        if st.get("recording"):
            msgs.append(f"<b>REC</b> {st['recording']}: {st['recording_count']} frames (press again to stop)")
        if not st.get("vcam_running") and st.get("vcam_error"):
            first = st["vcam_error"].split(". ")[0].rstrip(".")
            msgs.append(f"<small>{first}. See README > Virtual camera setup.</small>")
        self.msg_label.setText("<br>".join(msgs))

    # ---- shutdown --------------------------------------------------------------------------
    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.pipeline.stop()
        self.pipeline.join(timeout=5.0)
        try:
            self.config.save()
        except OSError:
            pass
        event.accept()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="webcam_filters", description="Gesture-triggered virtual camera")
    parser.add_argument("--config", type=Path, default=USER_CONFIG_PATH, help="config file (default: config.json)")
    parser.add_argument("--camera", type=int, help="webcam index override")
    args = parser.parse_args(argv)

    config = Config(args.config)
    if args.camera is not None:
        config.set("camera.index", args.camera)

    app = QApplication(sys.argv[:1])
    app.setApplicationName("Webcam Filters")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)

    pipeline = Pipeline(config)
    pipeline.start()
    window = ControlPanel(config, pipeline)
    window.show()

    # Let Ctrl+C in the terminal close the app cleanly.
    signal.signal(signal.SIGINT, lambda *_: window.close())
    keepalive = QTimer()
    keepalive.timeout.connect(lambda: None)
    keepalive.start(200)

    code = app.exec()
    if pipeline.is_alive():
        pipeline.stop()
        pipeline.join(timeout=5.0)
    return code


if __name__ == "__main__":
    sys.exit(main())
