"""Analyse recorded gesture samples against the current detector.

Usage:  python -m tools.analyze_samples [samples/*.jsonl ...]

For every recorded session it reports how often MediaPipe found 0/1/2 hands,
the rule sub-scores, and, by replaying the frames through the real debouncer,
how many times the gesture would have triggered. Gesture sessions should
trigger; "not_gesture" sessions should not.
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

from tools.samples import load_sessions
from webcam_filters.config import Config
from webcam_filters.gestures import GESTURES
from webcam_filters.state_machine import GestureDebouncer


def pct(values, q):
    return float(np.percentile(values, q)) if len(values) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--gesture", default=None, help="gesture name (default: active gesture in config)")
    args = ap.parse_args()

    config = Config()
    gname = args.gesture or config.get("ui.active_gesture")
    gesture = GESTURES.get(gname)(config.get(f"gestures.{gname}", {}))
    deb_cfg = config.section("gesture_debounce")
    sessions = load_sessions(args.files)
    if not sessions:
        print("No samples found. Record some in the app with G (gesture) / N (not gesture).")
        return

    totals: dict[str, dict] = {}
    print(f"Gesture: {gesture.display_name}   on_threshold={deb_cfg['on_threshold']}\n")
    for path, label, frames in sessions:
        deb = GestureDebouncer(deb_cfg)
        confs, triggers, active_frames = [], 0, 0
        hand_counts = Counter()
        sub = {"index": [], "thumb": [], "curled": []}
        prev = False
        for i, r in enumerate(frames):
            reading = gesture.evaluate(r)
            confs.append(reading.confidence)
            hand_counts[min(len(r.hands), 2)] += 1
            for h in reading.info.get("per_hand", []):
                for k in sub:
                    sub[k].append(h[k])
            active = deb.update(reading.confidence, r.timestamp if r.timestamp else i / 30)
            triggers += int(active and not prev)
            active_frames += int(active)
            prev = active
        n = len(frames)
        confs = np.asarray(confs)
        print(f"{path.name}  [{label}]  {n} frames")
        print(f"  hands found: 0={hand_counts[0] / n:.0%}  1={hand_counts[1] / n:.0%}  2={hand_counts[2] / n:.0%}")
        print(f"  confidence: median={pct(confs, 50):.2f}  p10={pct(confs, 10):.2f}  p90={pct(confs, 90):.2f}"
              f"  frames>=on={np.mean(confs >= deb_cfg['on_threshold']):.0%}")
        if sub["index"]:
            print("  per-hand median: " + "  ".join(f"{k}={pct(v, 50):.2f}" for k, v in sub.items()))
        print(f"  debounced: triggers={triggers}  active {active_frames / n:.0%} of the time\n")
        t = totals.setdefault(label, {"frames": 0, "triggers": 0, "active": 0, "sessions": 0})
        t["frames"] += n
        t["triggers"] += triggers
        t["active"] += active_frames
        t["sessions"] += 1

    print("Summary")
    for label, t in totals.items():
        print(f"  {label:12s} sessions={t['sessions']}  frames={t['frames']}  triggers={t['triggers']}  "
              f"active={t['active'] / max(1, t['frames']):.0%}")
    print("\nGoal: every 'gesture' session triggers (active close to 100% after the hold delay),")
    print("and 'not_gesture' sessions have 0 triggers.")


if __name__ == "__main__":
    main()
