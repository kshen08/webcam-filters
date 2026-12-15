"""Download MediaPipe model files on first use."""

from __future__ import annotations

import urllib.request
from pathlib import Path

MODEL_URLS = {
    "selfie_segmenter.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
}


def ensure_model(path: Path) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path
    url = MODEL_URLS.get(path.name)
    if url is None:
        raise FileNotFoundError(f"Model {path} not found and no download URL is known for it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[models] downloading {path.name} ...")
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    return path
