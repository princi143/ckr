"""
CHAKRAVYUH - Military Hand/Patrol Signal Recognition (baseline)
===============================================================

Uses:
  - OpenCV webcam/video input
  - MediaPipe Holistic (hands + upper-body pose)
  - Temporal smoothing to reduce flickering
  - Rule-based recognition for a starter set of signals

IMPORTANT:
  This is a prototype, not a certified military signalling system.
  The poster contains some whole-body/dynamic/vehicle signals that cannot
  be reliably inferred from hand landmarks alone. This baseline supports
  clear static hand signs and approximate upper-body patterns. Validate
  with recorded data before using it for any operational purpose.

Install (recommended Python 3.10 or 3.11):
  pip install opencv-python mediapipe==0.10.21 numpy

Run:
  python chakravyuh_gesture.py
  python chakravyuh_gesture.py --camera 1
  python chakravyuh_gesture.py --video patrol_demo.mp4

Keys:
  q / ESC : quit
  c       : clear gesture history
  s       : save current frame
"""

import argparse
import collections
import math
import time

import cv2
import mediapipe as mp
import numpy as np


# --------------------------- Configuration ---------------------------

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

MIN_DETECTION_CONFIDENCE = 0.65
MIN_TRACKING_CONFIDENCE = 0.65

# Require a gesture to persist across several frames before announcing it.
SMOOTHING_WINDOW = 12
MIN_VOTES = 8

# A result below this score is treated as uncertain.
MIN_RULE_CONFIDENCE = 0.70

# Set to True to mirror the webcam preview (more natural for the user).
MIRROR_VIEW = True


# --------------------------- MediaPipe setup --------------------------

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, float(value)))


def landmark_xy(landmarks, index):
    """Return normalized x,y for a MediaPipe landmark list."""
    p = landmarks.landmark[index]
    return np.array([p.x, p.y], dtype=np.float32)


def distance(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def angle_2d(a, b, c):
    """Angle ABC in degrees."""
    ba = np.asarray(a) - np.asarray(b)
    bc = np.asarray(c) - np.asarray(b)
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-6:
        return 0.0
    cosang = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))


# --------------------------- Hand features ----------------------------

# MediaPipe hand landmark indices:
# wrist=0; thumb tip=4; index tip=8; middle tip=12; ring tip=16; pinky tip=20
FINGER_TIPS = [8, 12, 16, 20]
FINGER_PIPS = [6, 10, 14, 18]


def hand_features(hand_landmarks):
    """
    Estimate finger extension and thumb-up state.
    This is orientation-tolerant for the four fingers because it compares
    tip-to-MCP distances against PIP-to-MCP distances.
    """
    lm = hand_landmarks.landmark
    wrist = np.array([lm[0].x, lm[0].y], dtype=np.float32)

    extended = []
    for tip_i, pip_i in zip(FINGER_TIPS, FINGER_PIPS):
        tip = np.array([lm[tip_i].x, lm[tip_i].y], dtype=np.float32)
        pip = np.array([lm[pip_i].x, lm[pip_i].y], dtype=np.float32)
        mcp_i = pip_i - 1
        mcp = np.array([lm[mcp_i].x, lm[mcp_i].y], dtype=np.float32)

        # Finger is likely extended if its tip is farther from its MCP
        # than its PIP is, with a small margin.
        extended.append(distance(tip, mcp) > distance(pip, mcp) * 1.12)

    thumb_tip = np.array([lm[4].x, lm[4].y], dtype=np.float32)
    thumb_ip = np.array([lm[3].x, lm[3].y], dtype=np.float32)
    thumb_mcp = np.array([lm[2].x, lm[2].y], dtype=np.float32)
    index_mcp = np.array([lm[5].x, lm[5].y], dtype=np.float32)

    # Thumb extension based on distance from index MCP and thumb MCP.
    thumb_extended = (
        distance(thumb_tip, index_mcp) >
        distance(thumb_ip, index_mcp) * 1.18
        and distance(thumb_tip, thumb_mcp) > distance(thumb_ip, thumb_mcp) * 1.12
    )

    # Thumb-up is a more specific vertical orientation check.
    thumb_up = (
        thumb_tip[1] < thumb_ip[1] - 0.035
        and thumb_tip[1] < wrist[1] - 0.06
    )

    count = int(sum(extended))
    all_fingers_folded = count == 0 and not thumb_extended
    open_palm = count >= 4 and thumb_extended

    return {
        "extended": extended,
        "count": count,
        "thumb_extended": bool(thumb_extended),
        "thumb_up": bool(thumb_up),
        "fist": bool(all_fingers_folded),
        "open_palm": bool(open_palm),
    }



def is_ok_sign(hand_landmarks):
    """Detect an approximate OK-circle hand shape (used for Message Received)."""
    lm = hand_landmarks.landmark
    thumb_tip = np.array([lm[4].x, lm[4].y], dtype=np.float32)
    index_tip = np.array([lm[8].x, lm[8].y], dtype=np.float32)
    middle_tip = np.array([lm[12].x, lm[12].y], dtype=np.float32)
    ring_tip = np.array([lm[16].x, lm[16].y], dtype=np.float32)
    pinky_tip = np.array([lm[20].x, lm[20].y], dtype=np.float32)
    palm_scale = max(distance(
        np.array([lm[5].x, lm[5].y]), np.array([lm[17].x, lm[17].y])
    ), 0.04)
    circle = distance(thumb_tip, index_tip) < palm_scale * 0.35
    other_fingers_up = (
        middle_tip[1] < lm[10].y and
        ring_tip[1] < lm[14].y and
        pinky_tip[1] < lm[18].y
    )
    return bool(circle and other_fingers_up)


def classify_safe_added_gestures(hand_landmarks, points, motion_state):
    """
    Adds general communication/safety gestures only.
    Does not classify combat commands, weapon signals, or chemical-agent signals.
    """
    f = hand_features(hand_landmarks)

    if is_ok_sign(hand_landmarks):
        return "MESSAGE RECEIVED", 0.82

    # General pointing cue: one index finger extended, other three folded.
    if f["extended"][0] and not any(f["extended"][1:]):
        return "POINTING / YOU", 0.76

    # General downward cue: one or both wrists below the hip line.
    if points is not None:
        hip_y = (points["left_hip"][1] + points["right_hip"][1]) / 2
        wrist_y = (points["left_wrist"][1] + points["right_wrist"][1]) / 2
        if wrist_y > hip_y + 0.05:
            return "DOWN (possible)", 0.72

    # Come-here is a dynamic beckoning motion; require repeated wrist
    # direction changes rather than guessing from a single frame.
    if motion_state == "vertical_repeated":
        return "COME HERE (possible)", 0.70

    return None, 0.0


def classify_single_hand(hand_landmarks):
    """
    Recognize basic static hand signs shown in the poster.
    Numerical 1-5 and 6-9 are treated as the number of extended fingers;
    orientation-specific pointing numerals may need a trained classifier.
    """
    f = hand_features(hand_landmarks)

    if f["thumb_up"] and f["count"] <= 1:
        return "UNDERSTOOD", 0.88

    if f["fist"]:
        return "FIST / 0", 0.86

    if f["open_palm"]:
        return "OPEN PALM / 5", 0.90

    if f["count"] in (1, 2, 3, 4):
        # The poster's 6-9 are horizontal pointing configurations.
        # A simple finger count cannot reliably distinguish those from 1-4
        # without palm orientation and a user-specific convention.
        return f"{f['count']} FINGER(S)", 0.76

    return "UNKNOWN", 0.0


# --------------------------- Pose features ----------------------------

POSE = mp_pose.PoseLandmark


def get_pose_points(pose_landmarks):
    if pose_landmarks is None:
        return None
    lm = pose_landmarks.landmark
    ids = {
        "nose": POSE.NOSE.value,
        "left_shoulder": POSE.LEFT_SHOULDER.value,
        "right_shoulder": POSE.RIGHT_SHOULDER.value,
        "left_elbow": POSE.LEFT_ELBOW.value,
        "right_elbow": POSE.RIGHT_ELBOW.value,
        "left_wrist": POSE.LEFT_WRIST.value,
        "right_wrist": POSE.RIGHT_WRIST.value,
        "left_hip": POSE.LEFT_HIP.value,
        "right_hip": POSE.RIGHT_HIP.value,
    }
    out = {}
    for name, idx in ids.items():
        p = lm[idx]
        if getattr(p, "visibility", 1.0) < 0.35:
            return None
        out[name] = np.array([p.x, p.y], dtype=np.float32)
    return out


def pose_gesture(points, left_hand, right_hand, motion_state):
    """
    Approximate classification of selected poster signals.
    These are heuristics, not a validated military-sign classifier.
    """
    if points is None:
        return None, 0.0

    ls, rs = points["left_shoulder"], points["right_shoulder"]
    le, re = points["left_elbow"], points["right_elbow"]
    lw, rw = points["left_wrist"], points["right_wrist"]
    nose = points["nose"]
    lh, rh = points["left_hip"], points["right_hip"]

    shoulder_y = (ls[1] + rs[1]) / 2.0
    hip_y = (lh[1] + rh[1]) / 2.0

    left_above_head = lw[1] < nose[1] - 0.04
    right_above_head = rw[1] < nose[1] - 0.04
    one_arm_up = left_above_head ^ right_above_head
    both_arms_up = left_above_head and right_above_head

    left_fist = bool(left_hand and left_hand.get("fist"))
    right_fist = bool(right_hand and right_hand.get("fist"))
    left_open = bool(left_hand and left_hand.get("open_palm"))
    right_open = bool(right_hand and right_hand.get("open_palm"))

    # Halt: one arm raised with an open palm.
    if one_arm_up and ((left_above_head and left_open) or
                       (right_above_head and right_open)):
        return "HALT", 0.88

    # Freeze: one arm raised with a closed fist.
    if one_arm_up and ((left_above_head and left_fist) or
                       (right_above_head and right_fist)):
        return "FREEZE", 0.86

    # Assemble: both arms raised; waving/assembly motion is approximated
    # by both hands being raised. Motion confirmation can be added with data.
    if both_arms_up:
        return "ASSEMBLE (possible)", 0.72

    # Stop, look, listen, smell: one hand near the ear/head.
    ear_left = np.array([ls[0] - 0.045, nose[1] + 0.04])
    ear_right = np.array([rs[0] + 0.045, nose[1] + 0.04])
    if distance(lw, ear_left) < 0.16 or distance(rw, ear_right) < 0.16:
        return "STOP, LOOK, LISTEN, SMELL (possible)", 0.72

    # Stop vehicle backing up: wrists cross around chest level.
    chest_y = shoulder_y + 0.18
    wrists_crossed = (
        (lw[0] - rw[0]) * (ls[0] - rs[0]) < 0
        and abs(lw[1] - rw[1]) < 0.20
        and min(lw[1], rw[1]) > shoulder_y - 0.05
        and max(lw[1], rw[1]) < chest_y + 0.22
    )
    if wrists_crossed:
        return "STOP VEHICLE (possible)", 0.72

    # Indicate distance: both arms spread away from the torso.
    shoulder_width = max(distance(ls, rs), 0.08)
    wrist_span = distance(lw, rw)
    arms_out = (
        wrist_span > shoulder_width * 1.8
        and abs(lw[1] - shoulder_y) < 0.28
        and abs(rw[1] - shoulder_y) < 0.28
    )
    if arms_out:
        return "INDICATE DISTANCE (possible)", 0.70

    # Double time / slow down are dynamic gestures; only report if a
    # temporal wrist movement pattern has been observed.
    if motion_state == "vertical_repeated":
        if left_fist or right_fist:
            return "DOUBLE TIME (possible)", 0.72
        return "SLOW DOWN (possible)", 0.70

    # I don't understand: both hands visible/open near waist level.
    if left_open and right_open and lw[1] > shoulder_y and rw[1] > shoulder_y:
        return "I DON'T UNDERSTAND (possible)", 0.70

    return None, 0.0


# --------------------------- Motion analysis ---------------------------

class MotionTracker:
    def __init__(self, maxlen=18):
        self.left = collections.deque(maxlen=maxlen)
        self.right = collections.deque(maxlen=maxlen)

    def update(self, points):
        if points is None:
            return
        self.left.append(points["left_wrist"].copy())
        self.right.append(points["right_wrist"].copy())

    def state(self):
        """
        Detect repeated vertical wrist movement as a weak dynamic cue.
        A production classifier should be trained on labelled gesture clips.
        """
        for seq in (self.left, self.right):
            if len(seq) < 10:
                continue
            ys = np.array([p[1] for p in seq], dtype=np.float32)
            diffs = np.diff(ys)
            signs = np.sign(diffs[np.abs(diffs) > 0.012])
            if len(signs) >= 5:
                reversals = int(np.sum(signs[1:] != signs[:-1]))
                amplitude = float(np.max(ys) - np.min(ys))
                if reversals >= 3 and amplitude > 0.10:
                    return "vertical_repeated"
        return None


# --------------------------- Main application -------------------------

class GestureApp:
    def __init__(self, source=0):
        self.source = source
        self.history = collections.deque(maxlen=SMOOTHING_WINDOW)
        self.last_label = "NO GESTURE"
        self.last_score = 0.0
        self.last_change = time.time()
        self.motion = MotionTracker()

        self.holistic = mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=False,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )

    def choose_hand_data(self, results):
        # MediaPipe Holistic exposes left/right hand landmarks.
        left = hand_features(results.left_hand_landmarks) if results.left_hand_landmarks else None
        right = hand_features(results.right_hand_landmarks) if results.right_hand_landmarks else None
        return left, right

    def smooth(self, label, score):
        if not label or score < MIN_RULE_CONFIDENCE:
            label = "UNCERTAIN"
        self.history.append(label)

        counts = collections.Counter(self.history)
        winner, votes = counts.most_common(1)[0]
        if votes >= MIN_VOTES:
            if winner != self.last_label:
                self.last_label = winner
                self.last_change = time.time()
            self.last_score = score if winner == label else 0.0
        else:
            self.last_score = 0.0

        return self.last_label, votes, self.last_score

    def run(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open video source {self.source}. "
                "Check camera index or video filename."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break

                if MIRROR_VIEW:
                    frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = self.holistic.process(rgb)
                rgb.flags.writeable = True

                # Draw pose and hand landmarks.
                if results.pose_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
                    )
                if results.left_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, results.left_hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )
                if results.right_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, results.right_hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )

                left_hand, right_hand = self.choose_hand_data(results)

                points = get_pose_points(results.pose_landmarks)
                self.motion.update(points)
                motion_state = self.motion.state()

                label, score = pose_gesture(
                    points, left_hand, right_hand, motion_state
                )

                # Add general communication/safety gestures.
                # Check each visible hand; keep the highest-confidence result.
                safe_candidates = []
                for hand_landmarks in (
                    results.left_hand_landmarks,
                    results.right_hand_landmarks,
                ):
                    if hand_landmarks is not None:
                        safe_label, safe_score = classify_safe_added_gestures(
                            hand_landmarks, points, motion_state
                        )
                        if safe_label is not None:
                            safe_candidates.append((safe_label, safe_score))
                if safe_candidates:
                    safe_label, safe_score = max(
                        safe_candidates, key=lambda item: item[1]
                    )
                    if label is None or safe_score > score:
                        label, score = safe_label, safe_score

                # If no body signal is detected, show a static hand sign.
                if label is None:
                    candidates = []
                    if left_hand and results.left_hand_landmarks:
                        hand_label, hand_score = classify_single_hand(
                            results.left_hand_landmarks
                        )
                        if hand_label != "UNKNOWN":
                            candidates.append((hand_label, hand_score))
                    if right_hand and results.right_hand_landmarks:
                        hand_label, hand_score = classify_single_hand(
                            results.right_hand_landmarks
                        )
                        if hand_label != "UNKNOWN":
                            candidates.append((hand_label, hand_score))

                    if candidates:
                        label, score = max(candidates, key=lambda item: item[1])
                    else:
                        label, score = "UNCERTAIN", 0.0

                stable_label, votes, stable_score = self.smooth(label, score)

                # UI
                cv2.rectangle(frame, (12, 12), (frame.shape[1] - 12, 112), (20, 20, 20), -1)
                cv2.putText(
                    frame, f"CHAKRAVYUH GESTURE: {stable_label}",
                    (28, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 180), 2
                )
                cv2.putText(
                    frame, f"Votes: {votes}/{SMOOTHING_WINDOW} | Rule score: {score:.2f}",
                    (28, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 1
                )
                cv2.putText(
                    frame, "q/ESC: quit   c: clear history   s: save frame",
                    (22, frame.shape[0] - 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1
                )

                cv2.imshow("CHAKRAVYUH - Military Gesture Recognition", frame)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27):
                    break
                elif key == ord("c"):
                    self.history.clear()
                    self.last_label = "NO GESTURE"
                    self.last_score = 0.0
                elif key == ord("s"):
                    filename = f"chakravyuh_frame_{int(time.time())}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"Saved {filename}")

        finally:
            cap.release()
            self.holistic.close()
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="CHAKRAVYUH gesture recognition")
    parser.add_argument(
        "--camera", type=int, default=CAMERA_INDEX,
        help="Webcam index (default: 0)"
    )
    parser.add_argument(
        "--video", type=str, default=None,
        help="Optional video file path instead of webcam"
    )
    args = parser.parse_args()

    source = args.video if args.video else args.camera
    app = GestureApp(source)
    app.run()


if __name__ == "__main__":
    main()