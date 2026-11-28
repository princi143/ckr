"""Quick synthetic-landmark sanity check for live_patrol_monitor.py's pure
gesture-classification functions -- no camera, no mediapipe/ultralytics
needed, same spirit as the project's own tests/test_gesture_classification.py.
Run: python3 _sanity_check_gestures.py
"""
import numpy as np
from live_patrol_monitor import classify_static_gesture, finger_states, is_call_sign, GestureEngine

WRIST = (0.5, 0.95)
X_POS = {"thumb": 0.40, "index": 0.46, "middle": 0.50, "ring": 0.54, "pinky": 0.58}


def finger_chain(x, extended, base_y=0.70, tip_y=0.25):
    """4 joints (mcp,pip,dip,tip) for one non-thumb finger."""
    mcp_y = base_y
    if extended:
        pip_y, dip_y, tip = base_y - 0.12, base_y - 0.24, tip_y
    else:
        # folded: tip curls back near the mcp
        pip_y, dip_y, tip = base_y - 0.05, base_y - 0.03, base_y - 0.02
    return [(x, mcp_y), (x, pip_y), (x, dip_y), (x, tip)]


def thumb_chain(extended, up=True):
    x = X_POS["thumb"]
    if extended and up:
        return [(x - 0.03, 0.80), (x, 0.70), (x + 0.02, 0.45), (x + 0.03, 0.20)]
    if extended and not up:
        # thumbs down: tip well below wrist
        return [(x - 0.03, 0.80), (x, 0.90), (x + 0.02, 1.05), (x + 0.03, 1.20)]
    return [(x - 0.03, 0.80), (x, 0.78), (x + 0.01, 0.76), (x + 0.02, 0.75)]


def make_hand(thumb="folded_up", index=False, middle=False, ring=False, pinky=False):
    lm = [None] * 21
    lm[0] = WRIST
    t = thumb_chain(extended=thumb in ("up", "down"), up=(thumb == "up"))
    lm[1], lm[2], lm[3], lm[4] = t
    for name, ext, base in (("index", index, 5), ("middle", middle, 9), ("ring", ring, 13), ("pinky", pinky, 17)):
        chain = finger_chain(X_POS[name], ext)
        lm[base], lm[base + 1], lm[base + 2], lm[base + 3] = chain
    return np.array(lm, dtype=np.float32)


cases = [
    ("OPEN_PALM",   make_hand(thumb="up", index=True, middle=True, ring=True, pinky=True)),
    ("CLOSED_FIST", make_hand(thumb="folded_up", index=False, middle=False, ring=False, pinky=False)),
    ("THUMBS_UP",   make_hand(thumb="up", index=False, middle=False, ring=False, pinky=False)),
    ("THUMBS_DOWN", make_hand(thumb="down", index=False, middle=False, ring=False, pinky=False)),
    ("INDEX_POINT", make_hand(thumb="folded_up", index=True, middle=False, ring=False, pinky=False)),
    ("PEACE_SIGN",  make_hand(thumb="folded_up", index=True, middle=True, ring=False, pinky=False)),
    ("THREE_FINGERS", make_hand(thumb="folded_up", index=True, middle=True, ring=True, pinky=False)),
    ("FOUR_FINGERS",  make_hand(thumb="folded_up", index=True, middle=True, ring=True, pinky=True)),
    ("CALL_SIGN",   make_hand(thumb="up", index=False, middle=False, ring=False, pinky=True)),
]

passed, failed = 0, 0
for expected, lm in cases:
    label, conf = classify_static_gesture(lm)
    ok = label == expected
    passed += ok
    failed += not ok
    print(f"{'OK  ' if ok else 'FAIL'} expected={expected:<13} got={label} (conf={conf:.2f})")

# OK sign: pinch thumb+index (tips together), other three up
ok_lm = make_hand(thumb="folded_up", index=False, middle=True, ring=True, pinky=True)
ok_lm[4] = (0.44, 0.60)  # thumb tip
ok_lm[8] = (0.44, 0.60)  # index tip, touching thumb tip (true pinch)
label, conf = classify_static_gesture(ok_lm)
ok = label == "OK_SIGN"
passed += ok
failed += not ok
print(f"{'OK  ' if ok else 'FAIL'} expected=OK_SIGN      got={label} (conf={conf:.2f})")

print(f"\n{passed} passed, {failed} failed out of {passed + failed}")

# --- motion / debounce engine smoke test -----------------------------
import time as _t
engine = GestureEngine()
fist = make_hand(thumb="folded_up")
t0 = _t.time()
fired_fist_held = False
for i in range(20):
    events = engine.process([fist], t0 + i * 0.05)
    if any(e[0] == "FIST_HELD" for e in events):
        fired_fist_held = True
print("FIST_HELD escalation after sustained hold:", "OK" if fired_fist_held else "FAIL")

# swipe: wrist moves left -> right across the window
engine2 = GestureEngine()
open_hand = make_hand(thumb="up", index=True, middle=True, ring=True, pinky=True)
fired_swipe = None
for i in range(10):
    h = open_hand.copy()
    h[0] = (0.2 + i * 0.07, 0.95)  # wrist sweeping rightwards
    events = engine2.process([h], t0 + i * 0.05)
    for e in events:
        if e[0].startswith("SWIPE"):
            fired_swipe = e[0]
print("Swipe detection:", fired_swipe or "FAIL")
