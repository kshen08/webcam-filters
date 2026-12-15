"""macOS camera permission (TCC) handling.

On macOS, camera access is granted to the *app that launched Python* (Terminal,
iTerm, Visual Studio Code, ...), not to Python itself. If access was never
requested, OpenCV's first open fails silently, so we ask explicitly first.
Requires ``pyobjc-framework-AVFoundation``; on other OSes this is a no-op.
"""

from __future__ import annotations

import sys
import threading

NOT_DETERMINED, RESTRICTED, DENIED, AUTHORIZED = 0, 1, 2, 3

DENIED_HELP = (
    "Camera access is denied for the app you launched this from. Open System Settings > "
    "Privacy & Security > Camera, enable Terminal / iTerm / Visual Studio Code (whichever you "
    "used), then fully quit and reopen that app."
)


def ensure_camera_permission(timeout_s: float = 60.0) -> tuple[bool, str]:
    """Return (ok, message). Prompts the user if permission was never requested."""
    if sys.platform != "darwin":
        return True, ""
    try:
        import AVFoundation as AV
    except ImportError:
        return True, ""  # can't check; let OpenCV try
    status = AV.AVCaptureDevice.authorizationStatusForMediaType_(AV.AVMediaTypeVideo)
    if status == AUTHORIZED:
        return True, ""
    if status == RESTRICTED:
        return False, "Camera access is restricted on this Mac (e.g. by Screen Time or MDM)."
    if status == DENIED:
        return False, DENIED_HELP
    print("[camera] requesting camera permission - please click 'Allow' in the macOS prompt")
    done = threading.Event()
    result = {"granted": False}

    def handler(granted):
        result["granted"] = bool(granted)
        done.set()

    AV.AVCaptureDevice.requestAccessForMediaType_completionHandler_(AV.AVMediaTypeVideo, handler)
    if not done.wait(timeout_s):
        return False, "Waiting for camera permission - click 'Allow' in the macOS prompt."
    return (True, "") if result["granted"] else (False, DENIED_HELP)
