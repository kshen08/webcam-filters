"""Train a small classifier on your recorded samples (gesture vs. not gesture).

Usage:  python -m tools.train_gesture_classifier [samples/*.jsonl ...]

The last 20% of every session is held out for validation (contiguous, so
neighbouring near-identical frames don't leak between train and validation).
The final model is trained on everything and written to the path in
config["gestures"]["clasped_peace_tower"]["classifier_path"]. Enable it with
"method": "classifier" in config.json.
"""

from __future__ import annotations

import argparse

import numpy as np

from tools.samples import load_sessions
from webcam_filters.classifier import LogisticModel
from webcam_filters.config import Config, resolve_path
from webcam_filters.gestures.clasped_peace_tower import DEFAULTS, feature_vector, rule_evaluate


def metrics(y, p, thr=0.5):
    pred = p >= thr
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    acc = float(np.mean(pred == (y == 1)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return f"acc={acc:.3f} precision={prec:.3f} recall={rec:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    args = ap.parse_args()
    config = Config()
    opts = {**DEFAULTS, **config.get("gestures.clasped_peace_tower", {})}
    sessions = load_sessions(args.files)
    labels = {lbl for _, lbl, _ in sessions}
    if not {"gesture", "not_gesture"} <= labels:
        print("Need samples of both labels. Record with G (gesture) and N (not gesture) in the app.")
        return

    Xtr, ytr, Xva, yva, rva = [], [], [], [], []
    for _, label, frames in sessions:
        y = 1.0 if label == "gesture" else 0.0
        cut = int(len(frames) * 0.8)
        for i, r in enumerate(frames):
            x = feature_vector(r, opts)
            if i < cut:
                Xtr.append(x)
                ytr.append(y)
            else:
                Xva.append(x)
                yva.append(y)
                rva.append(rule_evaluate(r, opts)[0])
    Xtr, ytr, Xva, yva = map(np.asarray, (Xtr, ytr, Xva, yva))
    print(f"train frames: {len(ytr)} ({int(ytr.sum())} gesture)   validation frames: {len(yva)} ({int(yva.sum())} gesture)")

    model = LogisticModel.fit(Xtr, ytr)
    print("validation, classifier :", metrics(yva, model.predict_proba(Xva)))
    on = config.get("gesture_debounce.on_threshold", 0.6)
    print(f"validation, rules (>= {on}):", metrics(yva, np.asarray(rva), on))

    final = LogisticModel.fit(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
    final.meta = {"frames": int(len(ytr) + len(yva)), "features": int(Xtr.shape[1])}
    out = resolve_path(opts["classifier_path"])
    final.save(out)
    print(f"\nSaved {out}. To use it, set gestures.clasped_peace_tower.method = \"classifier\" in config.json.")


if __name__ == "__main__":
    main()
