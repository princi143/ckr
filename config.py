"""
CHAKRAVYUH configuration.

All thresholds here are declared, tunable, and surfaced to the operator via the
API (/api/config). Nothing in the detection/alert pipeline is hardcoded to a
filename or a "fake pass" path — see modules/ for the real logic.
"""
from pathlib import Path

# --- Offline-operation hardening -------------------------------------------
# Ultralytics ships with telemetry/HUB sync enabled by default (settings['sync']
# = True). On a genuinely air-gapped deployment (no proxy to even fast-fail the
# connection) that can mean a real connect-timeout delay on first model load
# instead of an instant local no-op. Disabled here, at the top of the one
# config module every other module imports, so the attempt is never made at
# all rather than relying on it failing fast. Verified: wrapped in try/except
# because `ultralytics.settings` itself touches a config file on disk and
# should never be allowed to block app startup if that write fails too.
try:
    from ultralytics import settings as _yolo_settings
    _yolo_settings.update({"sync": False})
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
FOOTAGE_DIR = BASE_DIR / "footage"
PROCESSED_DIR = BASE_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

for d in (FOOTAGE_DIR, PROCESSED_DIR, REPORTS_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- Detection ---
YOLO_MODEL_NAME = "yolov8n.pt"       # pretrained, COCO class 0 = person
YOLO_PERSON_CLASS_ID = 0
YOLO_CONF_THRESHOLD = 0.35
YOLO_IOU_THRESHOLD = 0.45
TRACKER_CFG = "bytetrack.yaml"        # ultralytics built-in persistent tracker

# --- Movement analysis ---
FRAME_DIFF_THRESHOLD = 25             # pixel intensity delta to count as "changed"
FRAME_DIFF_MIN_AREA_RATIO = 0.0015    # min contour area / frame area to count as motion
OPTICAL_FLOW_MAG_THRESHOLD = 0.05     # mean flow magnitude considered "moving". Measured against two
                                       # synthetic clips: a static scene with sensor-noise-level jitter
                                       # gave a Farneback mean magnitude noise floor of ~0.0001-0.0002
                                       # px/frame, while mild swaying-foliage background motion measured
                                       # ~0.10-0.15 px/frame at 640x480. 0.05 sits well above the noise
                                       # floor and well below real background motion. The original 1.2
                                       # default never fired on real background motion and left every
                                       # background-motion frame stuck at UNCERTAIN instead of
                                       # BACKGROUND_MOVEMENT.
TEMPORAL_WINDOW_FRAMES = 15           # frames of history kept per tracked person
SLOW_MOVEMENT_MIN_DISPLACEMENT_PX = 3 # across the whole window, not frame-to-frame
STATIONARY_IOU_OVERLAP = 0.6          # bbox self-overlap frame-to-frame => "little/no movement"

# --- Threat scoring (operator-configurable; NOT a validated real-world probability) ---
THREAT_WEIGHTS = {
    "human_confirmed": 2,
    "sustained_movement_frames": 1,     # per consecutive frame of sustained movement, capped
    "high_confidence_detection": 1,     # conf > 0.7
    "multiple_people": 1,
}
THREAT_SUSTAINED_FRAMES_CAP = 10
THREAT_MEDIUM_SCORE = 3
THREAT_HIGH_SCORE = 6
ALERT_REVIEW_CRITERIA_FRAMES = 20   # consecutive frames of confirmed movement -> HIGH eligible

# --- Software-change governance ---
# Toggled via the pending-change approval workflow in app.py, never directly
# by a live /api/config PUT -- see HIGH_IMPACT_CONFIG_KEYS below. Read by
# IntegrityMonitor's background loop: when False, tamper checks are skipped,
# so disabling this is itself exactly the kind of change that should require
# a commander's sign-off, not take effect the instant someone requests it.
INTEGRITY_MONITORING_ENABLED = True

# Config keys that, when changed via PUT /api/config, are queued as a pending
# request requiring commander approval instead of applying immediately.
# Everything else in /api/config still applies immediately but is logged
# (see app.py's update_config) -- the distinction is "tunable knob" vs.
# "changes what the system is allowed to watch for at all".
HIGH_IMPACT_CONFIG_KEYS = {"INTEGRITY_MONITORING_ENABLED"}

# --- Blind-spot coverage alerting ---
# Fraction of the grid (0.0-1.0) that must be LOW-reliability before a
# coverage-degraded event is raised to the security log. See
# BlindSpotAnalyzer.check_coverage_alert() for the hysteresis behavior.
BLIND_SPOT_ALERT_THRESHOLD = 0.25

# --- Gesture recognition ---
GESTURE_DEBOUNCE_SECONDS = 1.5
GESTURE_MIN_DETECTION_CONFIDENCE = 0.6
GESTURE_MIN_TRACKING_CONFIDENCE = 0.5
# How many CONSECUTIVE frames a closed fist must be held before it escalates
# from the brief CLOSED_FIST pose to the FIST_HELD danger signal. At a typical
# 15-20 fps live feed this is roughly 1 second of held fist -- NOT yet
# verified against a real camera's actual frame rate; tune on the laptop.
GESTURE_DANGER_HOLD_FRAMES = 15
# Rolling window (seconds) of wrist position used to detect swipes and the
# distress wave -- a motion gesture older than this is ignored.
GESTURE_MOTION_WINDOW_S = 1.2
# Minimum left-right direction reversals within GESTURE_MOTION_WINDOW_S to
# count as a deliberate "attract attention" distress wave rather than a
# single swipe (which has 0-1 reversals).
GESTURE_DISTRESS_WAVE_REVERSALS = 3
# Both-hands-raised ("request assistance") signal: both wrists must sit above
# (numerically less than, since image y grows downward) this normalized
# y-fraction of the frame to count as "raised". This is a wrist-height
# heuristic, NOT true shoulder-relative pose estimation (no pose model is run
# here) -- a hand raised from a crouch or an unusual camera angle may not
# cross this line. Tune against a real camera before relying on it.
GESTURE_BOTH_HANDS_RAISED_Y_MAX = 0.45
# Consecutive frames both hands must stay raised before it escalates to the
# assistance-request danger signal (same stability-over-single-frame pattern
# as GESTURE_DANGER_HOLD_FRAMES, so one stray frame of both-open-palms
# in-transit can't trigger it).
GESTURE_BOTH_HANDS_HOLD_FRAMES = 10

# --- Multi-modal footage intelligence ---
# Heuristic classification of a frame's VISUAL FORMAT (daylight RGB /
# night-vision-tinted / dim RGB / indeterminate grayscale) from real pixel
# statistics -- see modules/input_classifier.py for the full rationale,
# including why thermal is never auto-detected (operator-selected only, and
# always flagged unsupported -- no thermal pipeline exists in this build).
INPUT_CLASSIFIER_SAMPLE_EVERY_N_FRAMES = 10   # classifying every frame is wasted CPU -- lighting doesn't change that fast
INPUT_CLASSIFIER_SMOOTHING_WINDOW = 8         # majority-vote window (in samples, not frames) to stop label flicker on borderline footage
NIGHT_VISION_CHANNEL_BALANCE_MAX = 12.0       # |mean(R) - mean(B)| must be at/below this -- true NVG carries no R/B color info
NIGHT_VISION_GREEN_DOMINANCE_MIN = 20.0       # mean(G) must exceed max(R,B) by at least this much
GRAYSCALE_SATURATION_MAX = 18.0               # HSV mean saturation (0-255) at/below this with no green tint = indeterminate grayscale
LOW_LIGHT_BRIGHTNESS_MAX = 60.0               # HSV mean value (0-255) at/below this (and not night-vision-shaped) = dim RGB
DAYLIGHT_SATURATION_MIN = 25.0                # HSV mean saturation at/above this = normal daylight color
THERMAL_PIPELINE_AVAILABLE = False            # no validated thermal-detection pipeline exists in this build -- see modules/input_classifier.py resolve_pipeline()
SUPPORTED_INPUT_MODES = ["auto", "daylight_rgb", "night_vision", "mountain_border", "thermal"]

# --- Zones ---
DEFAULT_ZONES = ["Zone Alpha", "Zone Bravo", "Zone Charlie"]

# --- Processing ---
MAX_UPLOAD_MB = 500
SUPPORTED_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
PROCESS_EVERY_N_FRAMES = 1   # set >1 to subsample for speed on CPU-only hosts
