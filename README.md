# CHAKRAVYUH — AI Border Surveillance Prototype

> **Repo status note:** this repo currently holds only the files that have
> been shared into it so far — `config.py`, `app.py`, `requirements.txt`,
> `users.json` (seeded demo credentials, see **Login** below),
> `chakravyuh_gesture.py` (the older MediaPipe-Holistic baseline), and the
> new **`live_patrol_monitor.py`** (see below). The `modules/` package and
> `static/index.html` that `app.py` imports and serves are **not yet in
> this repo**, so `python app.py` will not run as-is until those are added.
> `live_patrol_monitor.py` is self-contained and does not depend on
> `modules/`, so it runs fine on its own.

## New: `live_patrol_monitor.py` — live camera, human tags + all 17 gestures

A standalone script (no `modules/` dependency) that runs YOLOv8n + ByteTrack
for live human detection with on-screen track-ID tags (`Person #<id>`, not
name/identity recognition), alongside the full 17-gesture hand-signal
vocabulary described below, built on the current `mediapipe.tasks`
HandLandmarker API rather than the deprecated `solutions.holistic` API the
older `chakravyuh_gesture.py` baseline uses. See the script's own docstring
for install/run instructions, and `_sanity_check_gestures.py` for a
camera-free unit check of the gesture classification logic (synthetic
landmark coordinates, same spirit as `tests/test_gesture_classification.py`
described below — all 17 gesture paths currently pass).

A real (not simulated) backend: YOLOv8n person detection, ByteTrack persistent
tracking, frame-diff + optical-flow background-motion analysis, an explainable
threat-alert engine, Blind-Spot Intelligence (per-region coverage-confidence
mapping, with automatic threshold-crossing security-log alerts), multi-modal
footage input classification (heuristic daylight/night-vision/low-light
detection, with thermal always flagged as an unsupported pipeline rather than
silently guessed at), officer/commander auth with forced first-login password
change and software-tamper escalation, a two-tier config-change approval
workflow (commander sign-off for high-impact settings), a 17-gesture defense
hand-signal vocabulary (including a two-hand "request assistance" signal),
multi-zone management, verified offline operation, and measured
environmental-robustness results — served via FastAPI with a redesigned,
built-in web UI (graphite / ivory / copper / olive / steel command-center
theme, no CDN dependencies so it stays usable offline).

## What this is, honestly

This was built and tested in a cloud sandbox with **no webcam and a
restricted network** (only package registries + GitHub reachable). That
shaped a few things you should know before a demo:

1. **Live webcam + gesture recognition have not been run against a real
   camera or a real hand.** The gesture *classification logic* is real and
   unit-tested against synthetic hand-landmark coordinates (every one of the
   16 gestures, plus the fist-hold escalation and motion-wave detection —
   see `tests/test_gesture_classification.py`), but MediaPipe's real
   landmark output on an actual hand has not been checked against it. The
   `hand_landmarker.task` model also couldn't be downloaded here (this
   sandbox's network blocks `storage.googleapis.com`) — it downloads
   automatically the first time this runs on a machine with normal internet.
   **Run `python -m modules.gesture_recognition` on your laptop and
   physically test each gesture before the demo.**
2. Everything else — upload-video detection, tracking, movement
   classification, threat alerts, blind-spot mapping, auth, tamper
   detection, zones, reports, offline operation, and the live-webcam *video
   path* (not the gesture path) — has been run end-to-end against real
   footage through the actual HTTP/WebSocket API in this sandbox, not just
   unit-tested in isolation.

## Setup

```powershell
pip install -r requirements.txt
python app.py
```

Then open http://localhost:8000 — you'll see a login screen first (see
**Login** below). First run downloads `yolov8n.pt` (~6MB, from GitHub) and,
the first time a gesture feature is used, `hand_landmarker.task` (~8MB, from
Google). After that, **no internet connection is required** — see
"Offline operation" below for how that was actually verified, not just
assumed.

## Login

| Username | Password | Role |
|---|---|---|
| `officer1` | `officer123` | officer — screens live feeds, sees alerts |
| `commander` | `commander123` | commander — everything an officer sees, plus the Security Log (tamper/config-change alerts) |

**Change these before any real use** — they're seeded defaults in
`modules/auth.py`, and both accounts are flagged `must_change_password=True`
by default: the UI forces a password-change screen (a real server-side gate,
not decorative — see `checkAuth()`/`#changePwScreen` in `static/index.html`
and `POST /api/auth/change-password` in `app.py`) before either account can
reach the dashboard on first login. Changing it invalidates all of that
user's existing sessions. Failed login attempts are logged to the commander's
Security Log. If anyone edits `config.py`, `app.py`, or
`modules/threat_assessment.py` on disk while the server is running, a
background integrity check (SHA-256 hash comparison, runs every few seconds)
detects it and raises a security-log entry visible to the commander role —
this is the "alert goes to the higher authority if changes are made"
requirement. The same escalation now also covers **config changes made
through the UI/API**: tunable thresholds (YOLO confidence, alert score
cutoffs) apply immediately with a required reason and a full audit entry, but
settings marked high-impact (currently: turning off integrity monitoring
itself) are queued as a pending change that only a commander can approve or
reject via `GET /api/config/pending` and
`POST /api/config/pending/{id}/approve|reject` — tested end-to-end via curl
(missing-reason rejection, immediate tunable apply, high-impact queuing,
role-gated approve/reject, mandatory rejection reason, double-approval
rejection).

## Feature-by-feature status

| Feature | Status |
|---|---|
| YOLOv8n person detection (real inference, no fake outputs) | **Tested** against OpenCV's own pedestrian benchmark clip, bounding boxes visually confirmed |
| Persistent tracking IDs (ByteTrack) | **Tested** — isolated per zone, no cross-zone corruption |
| Movement vs. background classification | **Tested** — synthetic foliage/static clips produced zero false person-alerts |
| Threat alerts (LOW/MEDIUM/HIGH, explainable, not a calibrated probability) | **Tested and recalibrated** — see "The HIGH-alert bug" below |
| **Blind-Spot Intelligence** (per-cell coverage-confidence grid) | **Tested** against a synthetic clip with a deliberately darkened/occluded region and a glare region — both correctly flagged LOW/MEDIUM with the right reasons; a clean well-lit video correctly shows all-HIGH (verified this wasn't a miscalibration — see "Blind-spot calibration check" below) |
| **Blind-spot auto-alerting** (threshold-crossing → security log, with hysteresis) | **Tested** — synthetic hysteresis test (`tests/test_blind_spot_alert.py`, degraded+recovered fire exactly once each, no flapping) and end-to-end against a live server (`synthetic_blindspot.mp4` uploaded via `/api/upload`, confirmed a `blind_spot_coverage_degraded` entry with the correct zone/fraction/frame appears in `/api/security-log`) |
| Officer/commander login + role-gated endpoints | **Tested** — session cookies, wrong-password rejection, commander-only Security Log |
| **Forced first-login password change** | **Tested** via curl — wrong-old-password rejection, weak-password rejection, successful change, old password dead afterward, new password works, all other sessions for that user invalidated |
| **Config-change approval workflow** (tunable vs. commander-approved high-impact) | **Tested** via curl — missing-reason rejection, immediate tunable apply with audit entry, high-impact change queued not applied, role-gated approve/reject, mandatory rejection reason, re-approval of an already-decided change rejected |
| Software/config tamper detection → commander alert | **Tested** — modified `config.py` on disk while server running, confirmed detection + security-log entry within one check cycle |
| **Offline operation** | **Tested** — full server (auth, upload, detection, tracking, alerts, report generation) run end-to-end with network access forcibly blocked; Ultralytics' default telemetry/sync explicitly disabled so no outbound attempt is made at all, not just failed fast |
| **Environmental robustness** (rain/fog/low-light/shadow/noise) | **Measured, not claimed** — see "Environmental robustness results" below |
| **Precision/recall/F1 ground-truth framework** | **Scaffold built and smoke-tested**; a tiny 2-frame hand-labeled demo runs end-to-end (see "Precision/recall" below) — real project-wide numbers are pending a larger annotation pass, explicitly not claimed here |
| **Multi-modal footage input classification** (daylight RGB / night-vision / low-light / indeterminate grayscale, heuristic) | **Tested** — 10 synthetic-frame unit tests (`tests/test_input_classifier.py`) covering every branch plus the thermal-caveat rule, a real-footage sanity check (`footage/vtest.avi` and `footage/synthetic_blindspot.mp4` both correctly auto-detected as daylight RGB), and end-to-end verification via the live server (auto mode and operator-forced `thermal` mode both confirmed through `/api/upload` → job report, with the thermal case's "unsupported pipeline" banner confirmed burned into the actual annotated output frame, not just the JSON) |
| Thermal input handling | **Deliberately never auto-detected** (see "Multi-modal footage intelligence" below for why) — operator-selectable, and always returns `pipeline_supported: false` with the required `THERMAL INPUT NOT SUPPORTED BY THE CURRENT MODEL.` message, both in the API response and burned into the annotated frame |
| Gesture recognition (17 poses/motions, incl. 3 danger/assistance signals) | **Classification logic unit-tested only** (synthetic landmarks, 15/15 pose + two-hand checks) — needs real webcam verification, see above |
| Multi-zone isolation | **Tested** — two zones processed concurrently, independent correct reports |
| Video upload end-to-end (API) | **Tested** — upload → background job → poll → CSV + annotated MP4 |
| Report CSV / annotated video export | **Tested** |

## Blind-Spot Intelligence

A 6×8 grid over each camera's frame, continuously scored on texture
(Laplacian variance — flags featureless/occluded patches), exposure (mean
brightness — flags underexposed/overexposed regions), and historical
detection-confidence (EMA — flags regions that consistently produce weak
detections). Each cell is HIGH/MEDIUM/LOW reliability with a plain-language
reason. `GET /api/zones/{zone_id}/blind-spots` returns the full grid;
`show_blind_spots: true` on the live WebSocket overlays it on the video.

**Blind-spot calibration check:** the first full-video test showed *every*
cell at HIGH reliability with zero MEDIUM/LOW, which is exactly the shape of
bug this project caught once before (a threshold that never fires — see the
optical-flow bug below). Rather than accept that, I built a synthetic test
with a deliberately darkened quadrant, an overexposed quadrant, and a
featureless quadrant, confirmed each was correctly flagged LOW/MEDIUM with
the right reason, then re-ran on degraded footage (see next section) where
real occlusion/glare regions were also correctly flagged. The all-HIGH
result on the clean benchmark video was genuine — that scene has no actual
blind spots — not a calibration miss.

**Automatic threshold alerting:** `BlindSpotAnalyzer.check_coverage_alert()`
tracks the fraction of LOW-reliability cells and raises a one-time
`blind_spot_coverage_degraded` security-log event when it crosses
`BLIND_SPOT_ALERT_THRESHOLD` (0.25 by default), with a matching
`blind_spot_coverage_recovered` event when it clears back below a lower
recovery threshold (hysteresis — 70% of the alert threshold — so a fraction
sitting right at the line doesn't flap an alert every frame). This fires from
both the live-webcam path and the upload-processing path. Tested two ways:
a synthetic unit test (`tests/test_blind_spot_alert.py`) that drives the
heuristic through a controlled dark→bright→dark cycle and confirms exactly
one `degraded` and one `recovered` event fire with no flapping in between;
and a full end-to-end run (`footage/synthetic_blindspot.mp4` uploaded through
the real `/api/upload` → background job → `/api/security-log`), which
confirmed a `degraded` event with the correct zone, fraction, and frame
number — that clip never recovers within its runtime, so the `recovered`
path there is unverified against real footage, only against the synthetic
unit test above.

## Multi-modal footage intelligence

`modules/input_classifier.py` classifies the VISUAL FORMAT of incoming
footage -- standard daylight RGB, green-tinted night-vision, dim-but-colored
low-light RGB, or indeterminate grayscale -- from real, measurable pixel
statistics (HSV saturation/value and per-channel color balance), smoothed
over a short majority-vote window so a single noisy frame can't flip the
displayed label. It runs on both the upload path and the live-webcam path
(same `resolve_pipeline()` function decides what either path is allowed to
claim, so they can never disagree), and the result -- detected type,
confidence, plain-language reason, and which pipeline is actually running --
is surfaced via `/api/input-modes`, in every `/ws/live` message and upload
job record, and burned directly into the annotated video output, not just
the JSON.

**Why thermal is never auto-detected:** a thermal/IR camera's output is a
false-color (or grayscale) palette applied to a heat map, not a pixel-stat
signature reliably distinguishable from, say, a warm sunset or a heavily
color-graded night-vision feed. Guessing "thermal" from color statistics
risks exactly the failure this project's brief explicitly warns against:
silently running ordinary RGB through the visible-light human-detection
model and reporting it as validated thermal detection. So thermal is
**operator-selected only** (`input_mode=thermal`), and selecting it always
returns `pipeline_supported: false` with the required
`THERMAL INPUT NOT SUPPORTED BY THE CURRENT MODEL.` message -- the frame is
still run through the standard YOLO model so the feed isn't blacked out, but
every surface (API, live UI, and the annotated video itself, via a red banner
burned into the frame) says plainly that the result isn't meaningful for
thermal imagery. Verified end-to-end: uploading `vtest.avi` with
`input_mode=thermal` through the real server produced a job report carrying
`pipeline_supported: false` and an annotated output video with the banner
genuinely rendered on every frame (confirmed by extracting and viewing a
frame, not just checking the code path).

**Honesty note on the night-vision/low-light heuristic:** this is a
per-frame pixel-statistics heuristic, not a trained classifier -- it can be
fooled by unusual real-world lighting (e.g. a frame dominated by a large
green object could register as night-vision-shaped on its own; the
majority-vote smoothing window reduces single-frame false flips but doesn't
eliminate scene-content false positives). `DetectedInputType.UNCERTAIN` and
`GRAYSCALE_UNKNOWN` exist specifically so the system says "ask the operator"
rather than forcing a confident-sounding guess when the signal is genuinely
ambiguous.

## Environmental robustness results

Per the explicit requirement to measure false alarms rather than claim
accuracy: 5 degraded clips (rain, fog, low-light, shadow, sensor noise) were
generated from the *same* real pedestrian footage used throughout testing
(`tests/gen_degraded_clips.py`), so any change in behavior is attributable to
the degradation, not to different content. Run through the real detection +
tracking pipeline (`tests/robustness_harness.py`,
`tests/track_stability_check.py`):

| Condition | Detection-count change vs. clean | Track-ID fragmentation vs. clean |
|---|---|---|
| Rain | −1.4% | **+16.7%** |
| Fog | −1.0% | **+16.7%** |
| Low light | +4.6% (more detections — see note) | **+33.3%** |
| Shadow occlusion | +0.2% | +5.6% |
| Sensor noise | −0.7% | **+27.8%** |

**Reading this honestly:** raw detection count barely moves under any
condition — YOLOv8n keeps finding people. The real weakness is **tracker
stability**: under rain/fog/low-light/noise, the same real person is more
often lost and re-acquired as a brand-new track ID. That's a genuine
false-alarm mechanism (one person logged as several separate "new" track
events) and the actual, measured cost of these conditions — not detection
failure. Low-light showing *more* detections than baseline is flagged, not
hidden: it's consistent with spurious detections on noise/texture in
near-dark frames and would need further investigation before trusting
low-light alert volume. Sample size note: the clean baseline has only 18
unique tracks over the test window, so these percentages are small counts
(e.g. "+16.7%" is 3 extra tracks) — real, but not large-sample statistics.

A natural next step (not yet built): raising ByteTrack's track buffer and/or
gating alert escalation on sustained presence (now that
`ALERT_REVIEW_CRITERIA_FRAMES` is actually wired in — see below) should
reduce fragmentation-driven false alarms; that would be worth measuring
before and after if there's time.

## Precision / recall / F1 (ground-truth framework)

The robustness numbers above are a false-alarm-rate *proxy* — they compare
degraded footage against itself, which never needed real ground truth. They
are **not** precision/recall against what was actually in the frame. Per the
instruction to never invent an accuracy percentage, here's what actually
exists for that:

- `tests/ground_truth_annotation.py` samples a video at a configurable
  stride, saves the sampled frames as images, and writes a JSON template
  (`person_count`/`boxes` per frame, schema documented in the file) for a
  human to fill in.
- `tests/score_against_ground_truth.py` runs the real `HumanDetector` against
  the same video and scores its output against the filled-in annotations via
  greedy IoU matching (falls back to a coarser count-only comparison for
  frames annotated with just a person count, and refuses to print any
  precision/recall/F1 figure at all for a file with zero labeled frames,
  rather than silently reporting nothing or a zero). Its matching logic has
  its own synthetic self-test (`--self-test`), independent of real footage.
- **`tests/ground_truth/vtest_demo/`** is a tiny worked example: 2 frames of
  `footage/vtest.avi` hand-labeled (by visual inspection of the saved frame
  images, not generated) with 4 and 5 person boxes respectively. Running the
  scorer against it gives a **real, measured** — but extremely small-sample —
  result: **precision 0.857, recall 0.667, F1 0.750** (TP=6, FP=1, FN=3 across
  those 2 frames, 9 ground-truth boxes total). This is a demonstration that
  the pipeline works end-to-end with genuine labeled data, **not** a
  validated accuracy claim for the project — 2 frames is nowhere near enough
  to generalize from, and it only covers one video's lighting/scene.

**Bottom line: trustworthy precision/recall/F1 numbers for this project are
pending a real annotation pass** (tens to low-hundreds of labeled frames
across multiple videos/conditions) — this framework makes that possible to
do quickly, it doesn't replace actually doing it.

## Offline operation

Verified by running the full server — login, upload, detection, tracking,
alerting, report generation — with network access forcibly broken
(`HTTPS_PROXY` pointed at a closed port, so any real network attempt fails
immediately rather than silently succeeding through an unblocked path). All
of it worked. Additionally, Ultralytics ships with telemetry/HUB sync
enabled by default; this is now explicitly disabled in `config.py` so the
app never even *attempts* an outbound call, rather than relying on one
failing fast. The only genuine one-time network dependencies are the initial
`yolov8n.pt` and `hand_landmarker.task` downloads, both cached locally after
first use.

## The HIGH-alert bug (found by measurement, not assumed away)

`config.py` declared `ALERT_REVIEW_CRITERIA_FRAMES = 20` with a comment
implying HIGH alerts should require ~20 frames of sustained movement — but
nothing in `threat_assessment.py` actually referenced it. The real gate was
purely additive scoring, which reached the HIGH threshold within 2-3 frames
of *any* person being detected and moving, regardless of how briefly. On the
real benchmark video this meant **every single frame raised a MEDIUM or HIGH
alert** — a system that flags everyone as a high threat flags no one
meaningfully. Fixed by actually wiring the sustained-frame count into the
HIGH decision (MEDIUM still fires promptly for any detected person, which is
reasonable — HIGH now requires real sustained presence). Measured before/after
on the same 300 frames: HIGH-level alerts dropped from the un-gated rate to
153 alerts (requiring sustained tracks), while MEDIUM stayed high as
expected for routine detections.

## Gesture recognition — 17-gesture defense hand-signal set

Real field units already use standardized silent hand signals when radio
isn't an option; this maps a subset of that vocabulary to a camera view of
one or two hands (MediaPipe HandLandmarker, `num_hands=2`, 21 landmarks per
hand):

**Static poses (one hand):** open palm, closed fist, thumbs up/down, index
point, peace sign, three fingers, four fingers, OK sign (pinch), call sign
("shaka").
**Motion (one hand):** swipe left/right/up/down.
**Danger/assistance signals** (wired to raise a real HIGH alert via
`ThreatEngine.raise_manual_alert()`, never just a silent UI action):
- **Fist held** ≥ ~1s (`GESTURE_DANGER_HOLD_FRAMES`) — matches the real
  military "danger/enemy in sight" signal (a held, raised fist).
- **Distress wave** — rapid side-to-side hand motion with ≥3 direction
  reversals in under 1.2s, the real "attract attention" distress motion.
- **Both hands raised** (needs both hands visible, both open-palm, both above
  a configurable wrist-height line, held ≥10 frames,
  `GESTURE_BOTH_HANDS_RAISED_Y_MAX`/`GESTURE_BOTH_HANDS_HOLD_FRAMES`) — the
  real "hands up / need help" signal used in hiking/diving/aviation distress
  signaling.

All 10 static poses, the fist-hold escalation, all 4 motion gestures, the
distress-wave reversal-counter, and the pure per-frame both-hands-raised
check are unit-tested with synthetic landmark data
(`tests/test_gesture_classification.py`) — 15/15 tests pass (10 static poses
+ 5 two-hand cases). The both-hands-raised hold/debounce state machine was
additionally exercised with an inline harness that drives it directly
(bypassing the real MediaPipe model, which can't download here) and confirmed
it fires exactly once after the hold threshold, resets when hands drop, and
the debounce window suppresses an immediate re-fire. **None of this has been
tested against a real hand**; in particular, re-check the OK-sign
pinch-distance threshold, the fist-hold frame count, and the both-hands-raised
height threshold against your laptop's actual camera, framing, and frame
rate — two-hand framing in particular needs a wider/farther shot than a
single-hand demo uses.

## Known limitations / bugs found and fixed while testing

- Ultralytics' tracker needed `lapx` as an extra dependency — added to
  `requirements.txt`.
- The background-motion optical-flow threshold was originally mis-calibrated
  (too high to ever fire) — retuned against a measured noise floor and a
  measured real-motion sample; documented inline in `config.py`.
- A `numpy.float32` value was leaking into track history and crashed the
  live WebSocket on a session's second frame — fixed by casting at the
  source.
- Originally shared one YOLO model instance across all zones; this silently
  wiped tracking history every time two zones alternated frames. Each zone
  now gets its own model instance.
- `mediapipe` on this Python version no longer ships the old
  `mediapipe.solutions.hands` API — rewritten against the current
  `mediapipe.tasks.python.vision.HandLandmarker` API.
- `ALERT_REVIEW_CRITERIA_FRAMES` was declared but dead code — see "The
  HIGH-alert bug" above.
- Precision/recall/F1 against real ground truth is a scaffold + a 2-frame
  demo only, not a validated project-wide number — see "Precision / recall /
  F1" above. Don't quote the demo's 0.857/0.667/0.750 as this project's
  accuracy; it's a worked example of the framework, not a result.
- The blind-spot auto-alert's `recovered` transition is verified by a
  synthetic unit test, not against real footage (the one real clip used for
  end-to-end testing never recovers within its runtime) — see "Blind-Spot
  Intelligence" above.
- Both seeded accounts (`officer1`, `commander`) require a password change on
  first login (`must_change_password`); this is intentional, not a bug, but
  means a fresh checkout needs that one extra step before the dashboard is
  reachable — see "Login" above.
- `.gitignore`'s pattern for ignoring uploaded raw footage only matched
  `.mp4`, even though `config.SUPPORTED_VIDEO_EXT` also accepts `.avi`,
  `.mov`, and `.mkv` — caught when manually testing the upload endpoint left
  stray `.avi` files showing up as untracked in `git status`. Extended to
  cover every supported extension.

## Honest scope note

This is a visible-light, single-camera-type video analytics layer — it does
**not** include thermal/IR, radar, seismic/acoustic sensors, or sensor
fusion, which real deployed border systems (towers, smart fences) rely on
heavily. It's best framed as a coverage-assurance and alerting layer that
could sit on top of existing CCTV, not a complete border-security system.
The genuinely differentiated idea here is Blind-Spot Intelligence — a
runtime, per-region reliability map — which addresses a real, documented
failure mode of deployed systems (towers seeing far less than their
advertised coverage, and attackers deliberately blinding sensors) that
plain person-detection demos don't address at all.

## Project structure

```
CHAKRAVYUH/
    app.py                     # FastAPI app: REST + WebSocket endpoints, auth-gated
    config.py                  # all tunable thresholds, documented, offline-hardened
    requirements.txt
    static/index.html          # built-in web UI (graphite/ivory/copper/olive/steel theme)
    modules/
        human_detection.py       # YOLO detection + tracking
        object_tracking.py       # IoU bookkeeping for stillness detection
        movement_analysis.py     # human vs background movement classification
        threat_assessment.py     # explainable alert engine + manual (gesture) alerts
        blind_spot.py            # coverage-confidence grid + threshold auto-alerting
        input_classifier.py      # multi-modal footage classification (daylight/night-vision/low-light); thermal is operator-selected only, never auto-detected
        gesture_recognition.py   # 17-gesture defense hand-signal recognizer (incl. 2-hand)
        auth.py                  # login, sessions, password change, software-integrity monitoring
        zone_manager.py          # multi-zone bookkeeping
        report_generator.py      # CSV / run reports
        video_input.py           # shared pipeline (upload + live)
    tests/
        gen_degraded_clips.py          # synthetic rain/fog/low-light/shadow/noise generator
        robustness_harness.py          # alert-rate comparison, clean vs degraded
        track_stability_check.py       # track-ID fragmentation comparison
        test_gesture_classification.py # synthetic-landmark unit tests for all 17 gestures
        test_blind_spot_alert.py       # synthetic hysteresis test for coverage auto-alerting
        test_input_classifier.py       # synthetic-frame tests for every input-type branch + the thermal-caveat rule
        ground_truth_annotation.py     # samples frames + writes a precision/recall annotation template
        score_against_ground_truth.py  # scores HumanDetector against labeled ground truth (IoU matching)
        ground_truth/vtest_demo/       # tiny 2-frame worked example of the above
    footage/, processed/, reports/, models/
```

## First run on your laptop (to actually verify webcam + gestures)

```powershell
python -m modules.gesture_recognition
```

This downloads the hand-landmarker model, opens your webcam, and prints
recognized gestures live (danger signals are marked). Test every pose in the
module's docstring, and confirm the fist-hold and distress-wave danger
signals trigger reliably, before relying on `/ws/gestures` for a demo.

## Frontend note

The polished `chakravyuh-d9tepngd.manus.space` site is a separate,
fully client-side simulated demo with no backend hook and no available
source. `static/index.html` here is this project's real UI, wired to this
real backend, in the graphite/ivory/copper/olive/steel theme. It was
redesigned for a more premium command-center look (inline SVG icon set, no
icon font or CDN so it stays usable with no internet access, subtle
transitions, a Coverage Reliability panel showing the Blind-Spot Intelligence
grid live on the Live Surveillance tab, an Alerts-by-Level chart drawn with
plain `<canvas>` rather than a charting library, and input-type selectors +
detected-type badges on the Upload and Live tabs) while keeping everything in
one dependency-free HTML file, consistent with the project's verified offline
operation -- adding a CDN font, icon set, or charting library would have
silently broken that guarantee, so none of the new UI uses one.
