"""
CHAKRAVYUH - Live Patrol Monitor
=================================
One live-camera loop that combines the two things the backend currently
does separately (and only against uploaded/websocket video, never a plain
local webcam window):

  1. Human detection + persistent tracking tags
     YOLOv8n (same `YOLO_MODEL_NAME`/thresholds as config.py) run through
     Ultralytics' built-in ByteTrack, so every detected person gets a
     stable on-screen tag: "Person #<id>  0.87". These are TRACK-ID tags,
     not name/identity recognition -- nothing in this project does facial
     recognition or looks up a real name, and this script doesn't either.
     If you actually need named-individual identification that's a very
     different (and much more sensitive) feature; ask if that's really
     what you want before building it.

  2. The full 17-gesture defense hand-signal vocabulary documented in
     README.md:
       Static (10): open palm, closed fist, thumbs up, thumbs down,
         index point, peace sign, three fingers, four fingers, OK sign,
         call sign ("shaka")
       Motion (4): swipe left / right / up / down
       Danger & assistance (3): fist held (~1s), distress wave (rapid
         side-to-side), both hands raised

     Built on MediaPipe's current Tasks API (HandLandmarker), NOT the
     deprecated `mediapipe.solutions.holistic` API that the older
     chakravyuh_gesture.py baseline uses -- README's own "Known
     limitations" section notes that API no longer ships on recent
     mediapipe versions, which is exactly what requirements.txt
     (mediapipe>=0.10.30) pulls in. This script only needs hands, no pose
     model, so it is lighter and faster than the holistic baseline.

Run from the project root (same folder as config.py, so it can import it
for the gesture thresholds -- falls back to the README's documented
defaults if config.py isn't importable):

    python live_patrol_monitor.py                     # webcam 0
    python live_patrol_monitor.py --camera 1
    python live_patrol_monitor.py --video patrol_demo.mp4
    python live_patrol_monitor.py --no-yolo            # gestures only, fastest

Install (this is a local GUI preview tool, separate from the server's
headless deployment -- it needs a GUI-capable OpenCV build):

    pip uninstall -y opencv-python-headless
    pip install opencv-python mediapipe ultralytics numpy

First run downloads yolov8n.pt (from GitHub, via ultralytics) and
hand_landmarker.task (from Google, auto-downloaded below) -- same
one-time network dependency the rest of the project already has. After
that it runs fully offline.

Keys: q / ESC quit, c clear gesture history, s save current frame.
"""

from __future__ import annotations

import argparse
import collections
import math
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Config: reuse the real project's config.py when run from the project
# root, otherwise fall back to the exact defaults documented there/in
# README.md so this script still works stand-alone.
# --------------------------------------------------------------------------
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import config as _cfg  # type: ignore

    YOLO_MODEL_NAME = _cfg.YOLO_MODEL_NAME
    YOLO_CONF_THRESHOLD = _cfg.YOLO_CONF_THRESHOLD
    YOLO_IOU_THRESHOLD = _cfg.YOLO_IOU_THRESHOLD
    TRACKER_CFG = _cfg.TRACKER_CFG
    GESTURE_DEBOUNCE_SECONDS = _cfg.GESTURE_DEBOUNCE_SECONDS
    GESTURE_MIN_DETECTION_CONFIDENCE = _cfg.GESTURE_MIN_DETECTION_CONFIDENCE
    GESTURE_MIN_TRACKING_CONFIDENCE = _cfg.GESTURE_MIN_TRACKING_CONFIDENCE
    GESTURE_DANGER_HOLD_FRAMES = _cfg.GESTURE_DANGER_HOLD_FRAMES
    GESTURE_MOTION_WINDOW_S = _cfg.GESTURE_MOTION_WINDOW_S
    GESTURE_DISTRESS_WAVE_REVERSALS = _cfg.GESTURE_DISTRESS_WAVE_REVERSALS
    GESTURE_BOTH_HANDS_RAISED_Y_MAX = _cfg.GESTURE_BOTH_HANDS_RAISED_Y_MAX
    GESTURE_BOTH_HANDS_HOLD_FRAMES = _cfg.GESTURE_BOTH_HANDS_HOLD_FRAMES
    _USED_PROJECT_CONFIG = True
except Exception:
    YOLO_MODEL_NAME = "yolov8n.pt"
    YOLO_CONF_THRESHOLD = 0.35
    YOLO_IOU_THRESHOLD = 0.45
    TRACKER_CFG = "bytetrack.yaml"
    GESTURE_DEBOUNCE_SECONDS = 1.5
    GESTURE_MIN_DETECTION_CONFIDENCE = 0.6
    GESTURE_MIN_TRACKING_CONFIDENCE = 0.5
    GESTURE_DANGER_HOLD_FRAMES = 15
    GESTURE_MOTION_WINDOW_S = 1.2
    GESTURE_DISTRESS_WAVE_REVERSALS = 3
    GESTURE_BOTH_HANDS_RAISED_Y_MAX = 0.45
    GESTURE_BOTH_HANDS_HOLD_FRAMES = 10
    _USED_PROJECT_CONFIG = False

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_LANDMARKER_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"

DANGER_GESTURES = {"FIST_HELD", "DISTRESS_WAVE", "BOTH_HANDS_RAISED"}

ALL_17_GESTURES = [
    "OPEN_PALM", "CLOSED_FIST", "THUMBS_UP", "THUMBS_DOWN", "INDEX_POINT",
    "PEACE_SIGN", "THREE_FINGERS", "FOUR_FINGERS", "OK_SIGN", "CALL_SIGN",
    "SWIPE_LEFT", "SWIPE_RIGHT", "SWIPE_UP", "SWIPE_DOWN",
    "FIST_HELD", "DISTRESS_WAVE", "BOTH_HANDS_RAISED",
]


def ensure_hand_landmarker_model() -> Path:
    """Download hand_landmarker.task on first run, same as the rest of the
    project already does -- cached locally after that."""
    HAND_LANDMARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not HAND_LANDMARKER_PATH.exists() or HAND_LANDMARKER_PATH.stat().st_size == 0:
        print(f"[setup] downloading hand_landmarker.task -> {HAND_LANDMARKER_PATH}")
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, HAND_LANDMARKER_PATH)
    return HAND_LANDMARKER_PATH


# --------------------------------------------------------------------------
# Pure geometry helpers -- operate on a plain (21, 2) numpy array of
# normalized (x, y) hand landmarks, same indexing MediaPipe uses:
#   wrist=0; thumb 1-4; index 5-8; middle 9-12; ring 13-16; pinky 17-20
# Kept dependency-free (no mediapipe import) so they can be unit-tested
# with synthetic coordinates, same spirit as the project's own
# tests/test_gesture_classification.py.
# --------------------------------------------------------------------------
FINGER_TIPS = [8, 12, 16, 20]
FINGER_PIPS = [6, 10, 14, 18]


def _dist(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def finger_states(lm: np.ndarray) -> dict:
    """Per-finger extension + thumb state, orientation-tolerant (tip-to-MCP
    vs pip-to-MCP distance comparison, same approach as the project's
    existing chakravyuh_gesture.py:hand_features())."""
    wrist = lm[0]
    extended = []
    for tip_i, pip_i in zip(FINGER_TIPS, FINGER_PIPS):
        mcp_i = pip_i - 1
        extended.append(_dist(lm[tip_i], lm[mcp_i]) > _dist(lm[pip_i], lm[mcp_i]) * 1.12)

    thumb_tip, thumb_ip, thumb_mcp, index_mcp = lm[4], lm[3], lm[2], lm[5]
    thumb_extended = (
        _dist(thumb_tip, index_mcp) > _dist(thumb_ip, index_mcp) * 1.18
        and _dist(thumb_tip, thumb_mcp) > _dist(thumb_ip, thumb_mcp) * 1.12
    )
    thumb_up = thumb_tip[1] < thumb_ip[1] - 0.035 and thumb_tip[1] < wrist[1] - 0.06
    thumb_down = thumb_tip[1] > thumb_ip[1] + 0.035 and thumb_tip[1] > wrist[1] + 0.06

    count = int(sum(extended))
    return {
        "extended": extended,
        "count": count,
        "thumb_extended": bool(thumb_extended),
        "thumb_up": bool(thumb_up),
        "thumb_down": bool(thumb_down),
        "fist": count == 0 and not thumb_extended,
        "open_palm": count >= 4 and thumb_extended,
    }


def is_ok_sign(lm: np.ndarray) -> bool:
    palm_scale = max(_dist(lm[5], lm[17]), 0.04)
    circle = _dist(lm[4], lm[8]) < palm_scale * 0.35
    others_up = lm[12][1] < lm[10][1] and lm[16][1] < lm[14][1] and lm[20][1] < lm[18][1]
    return bool(circle and others_up)


def is_call_sign(f: dict) -> bool:
    """Shaka: thumb + pinky extended, index/middle/ring folded."""
    idx, mid, ring, pinky = f["extended"]
    return f["thumb_extended"] and pinky and not idx and not mid and not ring


def classify_static_gesture(lm: np.ndarray) -> tuple[str | None, float]:
    """One frame, one hand -> (label, confidence) for the 10 static poses."""
    f = finger_states(lm)

    if is_ok_sign(lm):
        return "OK_SIGN", 0.85
    if f["thumb_up"] and f["count"] == 0:
        return "THUMBS_UP", 0.88
    if f["thumb_down"] and f["count"] == 0:
        return "THUMBS_DOWN", 0.86
    if f["fist"]:
        return "CLOSED_FIST", 0.88
    if f["open_palm"]:
        return "OPEN_PALM", 0.90
    if is_call_sign(f):
        return "CALL_SIGN", 0.80
    idx, mid, ring, pinky = f["extended"]
    if idx and not mid and not ring and not pinky:
        return "INDEX_POINT", 0.82
    if idx and mid and not ring and not pinky:
        return "PEACE_SIGN", 0.82
    if f["count"] == 3 and not f["thumb_extended"]:
        return "THREE_FINGERS", 0.75
    if f["count"] == 4 and not f["thumb_extended"]:
        return "FOUR_FINGERS", 0.75
    return None, 0.0


class HandMotionTracker:
    """Per-hand wrist-trajectory buffer, used for the 4 swipe gestures and
    the distress-wave danger signal."""

    def __init__(self, window_s: float):
        self.window_s = window_s
        self.points: collections.deque = collections.deque(maxlen=90)

    def update(self, wrist_xy, t: float) -> None:
        self.points.append((t, float(wrist_xy[0]), float(wrist_xy[1])))
        cutoff = t - self.window_s
        while self.points and self.points[0][0] < cutoff:
            self.points.popleft()

    def classify_swipe(self) -> str | None:
        if len(self.points) < 6:
            return None
        xs = np.array([p[1] for p in self.points])
        ys = np.array([p[2] for p in self.points])
        dx, dy = xs[-1] - xs[0], ys[-1] - ys[0]
        if abs(dx) < 0.18 and abs(dy) < 0.18:
            return None
        if abs(dx) > abs(dy) * 1.4:
            return "SWIPE_RIGHT" if dx > 0 else "SWIPE_LEFT"
        if abs(dy) > abs(dx) * 1.4:
            return "SWIPE_UP" if dy < 0 else "SWIPE_DOWN"
        return None

    def distress_wave_reversals(self) -> tuple[int, float]:
        if len(self.points) < 8:
            return 0, 0.0
        xs = np.array([p[1] for p in self.points])
        diffs = np.diff(xs)
        signs = np.sign(diffs[np.abs(diffs) > 0.01])
        if len(signs) < 3:
            return 0, 0.0
        reversals = int(np.sum(signs[1:] != signs[:-1]))
        amplitude = float(np.max(xs) - np.min(xs))
        return reversals, amplitude


class GestureEngine:
    """Owns the per-hand state machines for all 17 gestures and applies the
    project's own debounce/hold-frame thresholds from config.py."""

    def __init__(self):
        self.motion = {0: HandMotionTracker(GESTURE_MOTION_WINDOW_S), 1: HandMotionTracker(GESTURE_MOTION_WINDOW_S)}
        self.fist_hold_frames = {0: 0, 1: 0}
        self.both_hands_frames = 0
        self.last_fired: dict[str, float] = {}

    def _debounced(self, label: str, now: float) -> str | None:
        last = self.last_fired.get(label, 0.0)
        if now - last < GESTURE_DEBOUNCE_SECONDS:
            return None
        self.last_fired[label] = now
        return label

    def process(self, hands_lm: list[np.ndarray], now: float) -> list[tuple[str, float, bool]]:
        """hands_lm: list of up to 2 (21,2) arrays for this frame.
        Returns list of (label, confidence, is_danger) events fired this frame
        (after debounce) -- separate from the live on-screen per-hand label."""
        events: list[tuple[str, float, bool]] = []
        per_hand_label: dict[int, str] = {}

        for i, lm in enumerate(hands_lm[:2]):
            self.motion[i].update(lm[0], now)
            label, conf = classify_static_gesture(lm)
            per_hand_label[i] = label or "..."

            if label == "CLOSED_FIST":
                self.fist_hold_frames[i] += 1
            else:
                self.fist_hold_frames[i] = 0
            if self.fist_hold_frames[i] >= GESTURE_DANGER_HOLD_FRAMES:
                fired = self._debounced("FIST_HELD", now)
                if fired:
                    events.append((fired, 0.9, True))

            reversals, amplitude = self.motion[i].distress_wave_reversals()
            if reversals >= GESTURE_DISTRESS_WAVE_REVERSALS and amplitude > 0.10:
                fired = self._debounced("DISTRESS_WAVE", now)
                if fired:
                    events.append((fired, 0.85, True))
            else:
                swipe = self.motion[i].classify_swipe()
                if swipe:
                    fired = self._debounced(swipe, now)
                    if fired:
                        events.append((fired, 0.75, False))

            if label and label not in ("CLOSED_FIST",):
                fired = self._debounced(label, now)
                if fired:
                    events.append((fired, conf, False))

        both_open_raised = (
            len(hands_lm) >= 2
            and all(finger_states(h)["open_palm"] for h in hands_lm[:2])
            and all(h[0][1] < GESTURE_BOTH_HANDS_RAISED_Y_MAX for h in hands_lm[:2])
        )
        self.both_hands_frames = self.both_hands_frames + 1 if both_open_raised else 0
        if self.both_hands_frames >= GESTURE_BOTH_HANDS_HOLD_FRAMES:
            fired = self._debounced("BOTH_HANDS_RAISED", now)
            if fired:
                events.append((fired, 0.9, True))

        self._last_per_hand_label = per_hand_label
        return events


# --------------------------------------------------------------------------
# Live application
# --------------------------------------------------------------------------
def build_hand_landmarker():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    model_path = ensure_hand_landmarker_model()
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=GESTURE_MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=GESTURE_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=GESTURE_MIN_TRACKING_CONFIDENCE,
    )
    return mp_vision.HandLandmarker.create_from_options(options), mp


def run(args: argparse.Namespace) -> None:
    source = args.video if args.video else args.camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source {source!r}. Check camera index / file path.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    landmarker, mp = build_hand_landmarker()
    engine = GestureEngine()

    yolo_model = None
    if not args.no_yolo:
        from ultralytics import YOLO

        yolo_model = YOLO(YOLO_MODEL_NAME)

    print(f"[config] using {'project config.py' if _USED_PROJECT_CONFIG else 'built-in defaults'}")
    print("[gestures] watching for:", ", ".join(ALL_17_GESTURES))

    last_events: collections.deque = collections.deque(maxlen=6)
    frame_idx = 0
    fps_t0, fps_count, fps_val = time.time(), 0, 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1) if args.mirror else frame
            now = time.time()
            frame_idx += 1

            # --- 1. human detection + tracking tags --------------------
            if yolo_model is not None:
                results = yolo_model.track(
                    frame, persist=True, classes=[0], conf=YOLO_CONF_THRESHOLD,
                    iou=YOLO_IOU_THRESHOLD, tracker=TRACKER_CFG, verbose=False,
                )
                r = results[0]
                if r.boxes is not None:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        conf = float(box.conf[0]) if box.conf is not None else 0.0
                        tid = int(box.id[0]) if box.id is not None else -1
                        tag = f"Person #{tid}" if tid >= 0 else "Person"
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 220, 60), 2)
                        cv2.putText(frame, f"{tag}  {conf:.2f}", (x1, max(20, y1 - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 220, 60), 2)

            # --- 2. hand gesture recognition ----------------------------
            # HandLandmarker's VIDEO mode only requires a monotonically
            # increasing timestamp, not real wall-clock alignment -- using
            # the frame index avoids any chance of a same/earlier timestamp
            # being passed twice (which mediapipe rejects outright).
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, frame_idx)

            hands_lm = []
            if result.hand_landmarks:
                for hand in result.hand_landmarks:
                    hands_lm.append(np.array([[p.x, p.y] for p in hand], dtype=np.float32))
                    h, w = frame.shape[:2]
                    for p in hand:
                        cv2.circle(frame, (int(p.x * w), int(p.y * h)), 3, (0, 200, 255), -1)

            events = engine.process(hands_lm, now)
            for label, conf, is_danger in events:
                last_events.appendleft((label, conf, is_danger, now))
                tag = "DANGER/ASSISTANCE" if is_danger else "gesture"
                print(f"[{tag}] {label}  conf={conf:.2f}  frame={frame_idx}")

            # --- overlay --------------------------------------------------
            fps_count += 1
            if now - fps_t0 >= 1.0:
                fps_val = fps_count / (now - fps_t0)
                fps_count, fps_t0 = 0, now
            cv2.rectangle(frame, (10, 10), (frame.shape[1] - 10, 70), (20, 20, 20), -1)
            cv2.putText(frame, f"CHAKRAVYUH LIVE  |  FPS {fps_val:.1f}  |  hands: {len(hands_lm)}",
                        (22, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2)

            y = 100
            for label, conf, is_danger, ts in list(last_events):
                age = now - ts
                if age > 4.0:
                    continue
                color = (0, 0, 255) if is_danger else (255, 220, 0)
                cv2.putText(frame, f"{label} ({conf:.2f})", (22, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                y += 28

            cv2.imshow("CHAKRAVYUH - Live Patrol Monitor", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                last_events.clear()
            elif key == ord("s"):
                out = f"chakravyuh_live_{int(time.time())}.jpg"
                cv2.imwrite(out, frame)
                print(f"Saved {out}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="CHAKRAVYUH live human + gesture monitor")
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    parser.add_argument("--video", type=str, default=None, help="video file instead of webcam")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--no-mirror", dest="mirror", action="store_false")
    parser.add_argument("--no-yolo", action="store_true", help="skip human detection, gestures only (fastest)")
    parser.set_defaults(mirror=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
