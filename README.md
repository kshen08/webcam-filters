# webcam-filters

A Python virtual camera that sits between your webcam and Zoom or FaceTime (or Meet, Teams, Photo Booth, ...) and plays a transition effect when you make a hand gesture.

Two effects are included. Pick one in the control panel:

- **Fade to background.** You make the trigger gesture, and over about 1.5 seconds your body fades out until the video shows only the empty room, as if you'd vanished.
- **Clones (left and right).** Copies of you slide out from behind you to your left and right and fade in. They're slightly smaller, so they read as standing just behind you, and they move with you.

Make the gesture again (or release it, in *hold* mode) and the effect reverses. Zoom and FaceTime see the output as an ordinary webcam.

```
webcam ──► segmentation (MediaPipe) ──► fade into background plate ──► virtual camera ──► Zoom / FaceTime
      └──► hand landmarks ──► gesture ──► debounce ──► state machine ──┘
```

**How the effects work:**
1. Every frame, MediaPipe's selfie segmenter produces a mask of your body.
2. The mask is smoothed over time (so it doesn't flicker), filled in where the model is unsure about the middle of your body, grown slightly, and feathered (so the edge doesn't look cut out).
3. An eased progress value animates from 0 to 1 when the gesture triggers.
4. *Fade to background* blends the person region into a clean *background plate*, a picture of the empty room captured during calibration. *Clones* cuts you out with the mask, then scales, shifts, and composites copies onto the live frame, with the real you drawn in front. Clones doesn't need a background plate.

Transitions and gestures are plugins, so you can add a new one by dropping in a single file (see [How to add a new transition or gesture](#how-to-add-a-new-transition-or-gesture)).

---

## Contents

- [Prerequisites](#prerequisites)
- [One-time virtual camera setup](#one-time-virtual-camera-setup)
- [Installation](#installation)
- [Running](#running)
- [Selecting the camera in Zoom or FaceTime](#selecting-the-camera-in-zoom-or-facetime)
- [The control panel](#the-control-panel)
- [Calibrating the background](#calibrating-the-background)
- [Hotkeys](#hotkeys)
- [Performing the gesture](#performing-the-gesture)
- [Tuning gesture detection (debug mode, recording, classifier)](#tuning-gesture-detection)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [How to add a new transition or gesture](#how-to-add-a-new-transition-or-gesture)
- [Project layout](#project-layout)

---

## Prerequisites

- **Python 3.10 – 3.12**. MediaPipe doesn't publish wheels for newer Pythons yet. On macOS with Homebrew: `brew install python@3.12`.
- A webcam.
- A virtual camera backend for your OS (next section).
- A normal laptop CPU is enough. On an Apple-silicon MacBook the pipeline takes about 12 ms per 720p frame, well inside the 33 ms budget for 30 fps.

## One-time virtual camera setup

[pyvirtualcam](https://github.com/letmaik/pyvirtualcam) needs a virtual camera device to write into.

### macOS: OBS Virtual Camera

1. Install **OBS Studio 30 or newer**: `brew install --cask obs`, or download it from <https://obsproject.com>.
2. Open OBS once and click **Start Virtual Camera** (bottom right of the Controls panel). This installs the camera system extension.
3. If macOS asks, allow the extension in **System Settings → General → Login Items & Extensions → Camera Extensions** (older macOS: **Privacy & Security**). Reboot if OBS tells you to.
4. Click **Stop Virtual Camera** and quit OBS. webcam-filters drives the "OBS Virtual Camera" device itself, so OBS must not be running its own virtual camera at the same time.

### Windows: OBS Virtual Camera

1. Install **OBS Studio 30 or newer** from <https://obsproject.com>. The installer registers the "OBS Virtual Camera" device.
2. (Optional) Start and stop the virtual camera in OBS once to confirm it works, then quit OBS.

Alternatively, install [Unity Capture](https://github.com/schellingb/UnityCapture) and set `"backend": "unitycapture"` under `virtual_camera` in `config.json`.

### Linux: v4l2loopback

```bash
sudo apt install v4l2loopback-dkms            # Fedora: sudo dnf install v4l2loopback
sudo modprobe v4l2loopback devices=1 exclusive_caps=1 card_label="Webcam Filters"
```

`exclusive_caps=1` is required for Chrome and Zoom to list the device. To load it on every boot:

```bash
echo v4l2loopback | sudo tee /etc/modules-load.d/v4l2loopback.conf
echo 'options v4l2loopback devices=1 exclusive_caps=1 card_label="Webcam Filters"' | sudo tee /etc/modprobe.d/v4l2loopback.conf
```

If you have several `/dev/video*` devices, set `"device": "/dev/videoN"` under `virtual_camera` in `config.json`.

## Installation

```bash
git clone https://github.com/kshen08/webcam-filters.git
cd webcam-filters
python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The two MediaPipe models (about 8 MB) are downloaded into `models/` on first launch.

> Don't also install `opencv-python`. MediaPipe depends on `opencv-contrib-python`, and having both installed breaks `cv2`.

## Running

```bash
source .venv/bin/activate
python -m webcam_filters               # options: --camera 1  --config path/to/config.json
```

The control panel opens with a live preview. The virtual camera starts automatically. If it isn't available yet (for example, OBS isn't set up), the app keeps running and retries every 5 seconds.

**macOS camera permission:** macOS grants camera access to the app you launched Python from (Terminal, iTerm, or VS Code), not to Python. On first launch, click **Allow** in the prompt. If you denied it earlier, enable that app in **System Settings → Privacy & Security → Camera**, then fully quit and reopen it.

## Selecting the camera in Zoom or FaceTime

### Zoom

1. Start webcam-filters first.
2. In Zoom, open **Settings → Video → Camera** and pick **OBS Virtual Camera** (macOS or Windows) or **Webcam Filters** (Linux).
3. Optional: Zoom mirrors *your own* view by default (**Mirror my video**). Other participants always see the un-mirrored image.
4. If the camera isn't listed, quit Zoom completely and reopen it. Zoom only scans for cameras at startup.

### FaceTime (macOS)

FaceTime only accepts virtual cameras built as macOS *Camera Extensions*. OBS 30+ installs one. (Older OBS versions and other plugin-style virtual cameras don't appear in FaceTime.)

**Restart your Mac (or run `killall avconferenced`) once after installing OBS.** FaceTime's video is captured by a background system service, `avconferenced`, that normally runs from boot. If it started before the OBS camera existed, it can't use it. FaceTime lists *OBS Virtual Camera*, but selecting it silently keeps the MacBook camera, and the choice resets every time FaceTime opens. Running `killall avconferenced` (with FaceTime quit) is harmless: macOS relaunches the service immediately with an up-to-date camera list.

1. Start webcam-filters first.
2. In FaceTime, open the **Video** menu in the menu bar and choose **OBS Virtual Camera**. The same menu works during a call.
3. **Turn off FaceTime Reactions.** Reactions trigger full-screen effects from hand gestures, and two thumbs up sets off fireworks, so the Clasped Peace Tower can set them off. While the camera is in use, click the green camera icon in the menu bar (**Video Effects** in Control Center) and switch off **Reactions**.
4. FaceTime shows *you* a mirrored self-view. The other person sees the un-mirrored image.
5. If the camera isn't listed, quit FaceTime (⌘Q) and reopen it.
6. To confirm FaceTime is really using the virtual camera: the pass-through image looks just like your webcam. Press **F** to force the fade, or turn **Effects** off and on, and watch FaceTime.

FaceTime is stricter than Zoom about frame size. It only accepts frames that match the size the camera advertises, which is 1920×1080 for the OBS Camera Extension. webcam-filters detects this and scales its output to match automatically. If you set `virtual_camera.width/height` yourself, keep them at 1920×1080 on macOS.

This also works in other macOS apps that use the system camera picker: Photo Booth, QuickTime, Safari, Chrome, Messages, and so on.

## The control panel

| Control | What it does |
|---|---|
| **Effects ON / OFF** | Master switch. When OFF, the raw webcam feed passes straight through to the virtual camera, and segmentation and gesture detection are skipped to save CPU. |
| **Transition** | The effect to play: *Fade to background* or *Clones (left and right)*. Lists every registered transition. |
| **Gesture** | The trigger gesture. Lists every registered gesture (for now, *Clasped Peace Tower*). |
| **Trigger** | *Toggle*: each gesture flips between visible and invisible. *Hold*: you stay invisible only while you hold the gesture. |
| **Duration / Easing** | Length and curve of the fade. |
| **Status** | Current state (visible, fading out, invisible, fading in, calibrating), live gesture confidence, whether a background plate exists, virtual camera status, and FPS with per-frame processing time. |
| **Recalibrate background** | Starts background calibration (see below). |
| **Debug overlay** | Draws hand landmarks, the segmentation outline, and gesture scores on the preview, and prints them to the terminal. The overlay is never sent to Zoom. |
| **Force effect on / off** | Fades out or in without the gesture, for testing. |
| **Quit** | Releases the camera and virtual camera cleanly. |

Every change applies immediately, with no restart. The video pipeline runs in its own thread, so the panel never blocks frames. Panel settings are saved to `config.json` and restored on the next launch.

The preview mirrors by default because that feels natural; press **M** to toggle. The virtual camera output is never mirrored.

**Why PySide6 instead of Tkinter?** On macOS, all GUI code, including OpenCV's `cv2.imshow`, has to run on the main thread. So a separate OpenCV preview window can't coexist with a control panel while the pipeline runs in a background thread. Qt draws the preview inside the panel, handles hotkeys reliably even when a dropdown has focus, and installs with `pip` everywhere. Tkinter often isn't available at all on Homebrew or pyenv Pythons without an extra system package.

## Calibrating the background

The fade needs a picture of the empty room.

1. Press **C** (or click **Recalibrate background**).
2. A countdown appears (3 s by default). Step out of the camera's view.
3. The app captures frames for 2 s and keeps the per-pixel median, which removes noise and anything briefly moving.
4. Step back in. The plate is saved to `data/background.png` and reloaded on the next launch.

Recalibrate whenever the camera moves or the lighting changes. A stale plate shows up as a visible "ghost" region where you were standing.

## Hotkeys

The preview window must be focused.

| Key | Action |
|---|---|
| **E** | Effects on / off (master switch) |
| **C** | Calibrate background |
| **D** | Debug overlay on / off |
| **F** | Force the effect on / off (testing) |
| **R** | Reset: fade back in, cancel any toggle or force |
| **G** | Start or stop recording *gesture* samples |
| **N** | Start or stop recording *not gesture* samples |
| **M** | Mirror the preview |
| **Q** / **Esc** | Quit |

`Ctrl+C` in the terminal also shuts down cleanly.

## Performing the gesture

**Clasped Peace Tower:**

1. Bring both hands together in front of your chest or chin, palms facing each other.
2. Interlace or fold the middle, ring, and little fingers down around the other hand.
3. Extend **both index fingers straight up**, pressed together like a steeple.
4. Extend **both thumbs straight up**, side by side below the index fingers.
5. Hold for about 0.4 s. The *Gesture* bar fills, then the fade starts.

In *Toggle* mode, release the gesture and make it again to reappear (or press **R**). Hand tracking runs on the raw camera image, so the app can still see your hands while you're invisible.

Tips: keep both hands fully inside the frame, face your palms roughly sideways to the camera, and make sure your hands are well lit.

## Tuning gesture detection

Clasped hands are hard for MediaPipe Hands. The hands occlude each other, so it may report two hands, one merged hand, or nothing. The detector is built to cope with that:

- **Rule-based scoring (default).** For each detected hand it computes soft 0–1 scores: *index finger extended and pointing up*, *thumb extended and pointing up*, and *other fingers not pointing up* (weighted lightly, because interlocked fingers are often mis-tracked).
  - With two hands, it also requires the wrists and index fingertips to be close together.
  - If only one hand is detected (the usual occlusion case), it still accepts the pose with a small penalty (`allow_single_hand`).
- **Debouncing and hysteresis.** The per-frame confidence is smoothed, must stay above `on_threshold` for `hold_s` to switch on, and must stay below a lower `off_threshold` for `release_s` to switch off. This stops it flickering on and off.

### Step 1: observe with debug mode

Press **D** and make the gesture. The overlay and the terminal show, for example:

```
[debug] hands=1 h0[idx=0.92 th=0.81 curl=0.67] conf=0.71 ema=0.69 gesture=ON state=fading out
```

This tells you whether the problem is hand detection (`hands=0`), a specific sub-score (for example, `th` stays low because the thumbs get lost), or the thresholds.

### Step 2: record samples and analyse them

1. Press **G**, perform the gesture for 10–20 s (move a little, vary angle and distance), then press **G** again.
2. Press **N** and do ordinary things for 30–60 s: talk with your hands, touch your face, clasp your hands *without* raising fingers, point up with one finger, give a thumbs up. Press **N** again.
3. Run the analysis:

```bash
python -m tools.analyze_samples
```

It replays every session through the real detector and debouncer. It reports how often 0, 1, or 2 hands were found, the sub-score medians, and how many times the gesture would have triggered. The goal is that every *gesture* session triggers and *not_gesture* sessions have 0 triggers. Adjust the thresholds in `config.json` and re-run. No re-recording is needed.

### Step 3 (optional): train a classifier on your own samples

If the rules can't be tuned to your satisfaction:

```bash
python -m tools.train_gesture_classifier
```

This trains a small logistic-regression model (numpy only) on landmark features plus the rule sub-scores. It prints held-out accuracy next to the rule-based detector's accuracy, and saves `models/gesture_classifier.json`. To enable it, set `"method": "classifier"` under `gestures.clasped_peace_tower` in `config.json`. The same debouncing still applies.

## Configuration

`config.default.json` (committed) documents every tunable with its default. On first run it's copied to `config.json` (git-ignored), which is the file you edit. Keys missing from your `config.json` fall back to the defaults. The control panel writes its settings into the `ui` and `transition` sections.

| Section | Notable keys |
|---|---|
| `camera` | `index`, `width`, `height`, `fps` |
| `virtual_camera` | `enabled`, `width`/`height` (output size; `null` means match what the device advertises, which is 1920×1080 for OBS on macOS, otherwise the camera size), `backend` (`obs`, `v4l2loopback`, `unitycapture`, or `null` for auto), `device`, `retry_interval_s` |
| `ui` | `enabled`, `active_transition`, `active_gesture`, `trigger_mode` (`toggle`/`hold`), `debug_overlay`, `mirror_preview`, `preview_width` |
| `transition` | `duration_s`, `easing` (`linear`, `ease_in_out_cubic`, `ease_in_out_sine`, `ease_in_out_quad`, `ease_out_quad`, `smoothstep`) |
| `segmentation` | `input_width` (model input size; lower is faster), `temporal_smoothing` (0–1, higher means less flicker but more lag), `mask_low`/`mask_high` (contrast stretch of the soft mask), `solidify` (make the inside of your silhouette fully opaque), `hole_fill_confidence`, `mask_dilate_px`, `feather_px` |
| `hands` | `input_width`, `num_hands`, MediaPipe confidence thresholds |
| `gesture_debounce` | `score_smoothing`, `on_threshold`, `off_threshold`, `hold_s`, `release_s` |
| `calibration` | `countdown_s`, `capture_s`, `save_path` |
| `transitions.clones` | `count_per_side` (clones on each side), `spacing` (distance between neighbours as a fraction of frame width), `scale` (each step outward is this much smaller), `opacity`, `delay_s` (above 0, each clone lags further behind you in time, so the clones look like they move independently; try `0.15`), `edge_tighten` (pulls the clone's edge inward so it doesn't carry a halo of background) |
| `gestures.<name>` / `transitions.<name>` | Per-plugin options. For example, for the Clasped Peace Tower: `allow_single_hand`, `single_hand_penalty`, `[lo, hi]` ramps for each sub-score, and `method` (`rules`/`classifier`) |

## Troubleshooting

**Camera not found / "Waiting for camera..."**
- macOS: grant camera permission to the app you launch from (see [Running](#running)). The panel shows a specific message when access is denied.
- Another app (Zoom, FaceTime, Photo Booth, a browser tab) may hold the camera exclusively. Close it, or pick a different camera in Zoom first.
- Wrong camera: use `python -m webcam_filters --camera 1`, or set `camera.index` in `config.json`. iPhone Continuity Camera and virtual cameras also take index numbers.

**The preview shows a frozen image, an OBS placeholder, or the app's own output**
- The app is capturing from the *virtual camera* instead of your webcam. Camera numbering can change after installing OBS or when an iPhone appears as a Continuity Camera. Quit and start with `--camera 1` (or 2, ...) until the preview shows your live webcam, then set `camera.index` in `config.json`.

**Virtual camera not showing up in Zoom or FaceTime**
- Check the panel's *Virtual cam* status. If it says *not running*, hover over it for the exact error and redo the [one-time setup](#one-time-virtual-camera-setup).
- macOS: make sure OBS isn't running its own virtual camera, and that the camera extension was approved in System Settings.
- Start webcam-filters before Zoom or FaceTime, or restart the app (Zoom only enumerates cameras at launch).
- FaceTime selects OBS Virtual Camera but keeps showing (or switching back to) the MacBook camera: almost always FaceTime's capture service started before OBS was installed. Quit FaceTime, run `killall avconferenced` (macOS restarts it), and reopen FaceTime, or just reboot. To confirm, `/usr/bin/log show --last 5m --predicate 'process == "avconferenced"' | grep "captureDevice is nil"` shows the service rejecting the camera.
- If that doesn't help, check that the output size matches the device's advertised format. The panel's *Virtual cam* line should read `1920x1080`. Remove any `virtual_camera.width/height` override, restart webcam-filters, then reselect the camera in FaceTime.
- FaceTime: you need OBS 30 or newer. Older OBS versions use a plugin type FaceTime won't load. The extension must show as enabled in **System Settings → General → Login Items & Extensions → Camera Extensions**.
- Linux: load v4l2loopback with `exclusive_caps=1`.
- Zoom or FaceTime shows a frozen or black frame (or the OBS placeholder): webcam-filters isn't running. Start it again and re-select the camera.

**Flickering gesture detection**
- Turn on debug mode and watch which sub-score drops out.
- Increase `gesture_debounce.release_s` and/or lower `off_threshold` so short dropouts don't cancel the gesture. Increase `hold_s` or `on_threshold` if it triggers accidentally.
- Improve lighting and keep both hands fully in frame. Plain backgrounds behind your hands help MediaPipe.
- Record samples, run `python -m tools.analyze_samples`, and tune the per-gesture ramps, or train the classifier.

**Ghosting or a visible outline when invisible**
- Recalibrate the background (lighting or camera position changed).
- Increase `segmentation.mask_dilate_px` (covers hair and edge halos) and `feather_px` (softer edge).
- Increase `temporal_smoothing` if the mask edge shimmers.

**Lag or low FPS**
- Check *Performance* in the panel. Processing time should be well under 33 ms per frame for 30 fps.
- Lower `segmentation.input_width` (for example, 256) and `hands.input_width` (for example, 480), or set `camera.width/height` to 960×540.
- Close other heavy apps. On laptops, plug in power: battery saver throttles the CPU.
- If the preview lags but the output doesn't, reduce `ui.preview_width`.

**Everyone in the frame disappears (or gets cloned).** That's expected: the segmenter masks every person it sees, including reflections in windows or mirrors.

**Clones look hollow, cut off, or drag a patch of background with them**
- Hollow or see-through clones: keep `segmentation.solidify` on. Lowering `hole_fill_confidence` fills more aggressively.
- A halo or patch of wall around each clone: raise the first value of `transitions.clones.edge_tighten` (for example, `[0.6, 0.95]`), or lower `segmentation.mask_dilate_px`.
- Clones cut off at the frame edge: lower `spacing` or sit closer to the centre of the frame. Clones are cropped where they leave the picture.

**Fireworks, balloons, or confetti appear in FaceTime.** Those are FaceTime Reactions responding to the gesture. Turn them off (see [FaceTime](#facetime-macos)).

## How to add a new transition or gesture

You don't need to touch the pipeline or the UI. Add one file, and the dropdown picks it up on the next launch. Every module inside `webcam_filters/transitions/` and `webcam_filters/gestures/` is imported automatically.

### New transition

Create `webcam_filters/transitions/my_effect.py`:

```python
import cv2
import numpy as np

from webcam_filters.transitions import Transition, register_transition


@register_transition
class Pixelate(Transition):
    name = "pixelate"                 # stable id saved in config.json
    display_name = "Pixelate out"     # shown in the dropdown
    requires_background = True        # set False if you don't use the plate

    def apply(self, frame, mask, background, progress):
        # frame: BGR uint8 (H, W, 3); mask: float32 (H, W) in [0, 1]
        # background: BGR uint8 plate or None; progress: eased 0..1
        h, w = frame.shape[:2]
        block = 1 + int(progress * 40)
        small = cv2.resize(frame, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_LINEAR)
        pix = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        out = pix if background is None else cv2.addWeighted(pix, 1 - progress, background, progress, 0)
        a = mask[..., None]
        return (out * a + frame * (1 - a)).astype(np.uint8)
```

Options in `config.json → transitions.pixelate` are passed in as `self.options`.

### New gesture

Create `webcam_filters/gestures/thumbs_down.py`:

```python
from webcam_filters.detection import THUMB_MCP, THUMB_TIP
from webcam_filters.gestures import Gesture, GestureReading, register_gesture
from webcam_filters.hand_features import ramp, up_cos


@register_gesture
class ThumbsDown(Gesture):
    name = "thumbs_down"
    display_name = "Thumbs down"
    requires = frozenset({"hands"})

    def evaluate(self, results):
        best = 0.0
        for hand in results.hands:
            p = hand.points(results.aspect)                 # isotropic 2-D points, y down
            best = max(best, ramp(-up_cos(p, THUMB_MCP, THUMB_TIP), 0.6, 0.9))
        return GestureReading(held=best > 0.5, confidence=best, info={"hands": len(results.hands)})
```

`evaluate` judges only the current frame. Debouncing, hysteresis, toggle/hold logic, and the state machine are applied by the pipeline for every gesture. Options in `config.json → gestures.thumbs_down` arrive as `self.options`. `webcam_filters/hand_features.py` has reusable helpers: `finger_up_score`, `thumb_up_score`, `extension`, `straightness`, and `ramp`.

## Project layout

```
webcam_filters/
  app.py                 PySide6 control panel + preview, hotkeys, entry point
  pipeline.py            capture thread + processing thread, virtual camera output
  segmentation.py        MediaPipe selfie segmentation, smoothing, feathering
  hands.py               MediaPipe hand landmarker
  background.py          background plate calibration
  state_machine.py       gesture debouncer + visible/fading/invisible controller
  camera_permission.py   macOS camera permission request
  transitions/           transition plugins (base.py + one file per effect)
  gestures/              gesture plugins (base.py + one file per gesture)
  hand_features.py       landmark geometry helpers for gestures
  overlay.py             debug drawing
  recorder.py            labelled sample recording
  classifier.py          tiny numpy logistic regression
tools/
  analyze_samples.py     evaluate the detector on recorded samples
  train_gesture_classifier.py
config.default.json      every tunable, with defaults
```
