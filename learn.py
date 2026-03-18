#!/usr/bin/env python3
"""
learn.py — Unified face learning + recognition

Trains a single identity until leave-one-out accuracy exceeds --target-accuracy.
Each identity is stored in its own encodings_{name}.npy file so training never
mixes between people. Recognises all known identities while learning.

Usage:
    python learn.py --name alice
    python learn.py --name bob --target-accuracy 0.90
    python learn.py --name alice --recognize-only
"""

import face_recognition
import cv2
import numpy as np
import os
import time
import argparse

# ==================== ARGS ====================

parser = argparse.ArgumentParser(description="Unified face learning and recognition")
parser.add_argument("--name", required=True, help="Identity to train (e.g. alice, bob)")
parser.add_argument(
    "--target-accuracy", type=float, default=0.80,
    help="Stop learning when accuracy reaches this (default: 0.80)"
)
parser.add_argument(
    "--recognize-only", action="store_true",
    help="Skip learning; only run recognition against all known identities"
)
args = parser.parse_args()

TARGET = args.name
TARGET_ACCURACY = args.target_accuracy
RECOGNIZE_ONLY = args.recognize_only
SAVE_DIR = f"faces/{TARGET}"
ENC_FILE = f"encodings_{TARGET}.npy"

# ==================== PARAMS ====================

RECOG_THRESHOLD = 0.45     # max distance to display a name
LEARN_THRESHOLD = 0.42     # max distance to qualify for learning
TEMPORAL_TIME   = 0.4      # seconds face must be stable before capture
CONSENSUS_RATIO = 0.40     # fraction of existing encodings that must agree
BOOTSTRAP_MIN   = 10       # free-learning phase until this many encodings exist
SAVE_INTERVAL   = 0.8      # minimum seconds between captures
MAX_SESSION     = 100      # hard safety cap per session
MIN_FOR_GOAL    = 20       # minimum encodings before accuracy gate can trigger

# ==================== LOAD ====================

os.makedirs(SAVE_DIR, exist_ok=True)

# Load this identity's encodings (separate file per person)
target_encodings = (
    list(np.load(ENC_FILE, allow_pickle=True))
    if os.path.exists(ENC_FILE) else []
)

# Load ALL identities for recognition display
all_encodings: list = []
all_names:     list = []

for fname in os.listdir("."):
    if fname.startswith("encodings_") and fname.endswith(".npy"):
        ident = fname[len("encodings_"):-len(".npy")]
        encs = list(np.load(fname, allow_pickle=True))
        all_encodings.extend(encs)
        all_names.extend([ident] * len(encs))

# ==================== ACCURACY ====================

def _load_other_encodings(exclude_name: str) -> dict:
    """Return {name: [encodings]} for every identity except exclude_name."""
    result = {}
    for fname in os.listdir("."):
        if fname.startswith("encodings_") and fname.endswith(".npy"):
            ident = fname[len("encodings_"):-len(".npy")]
            if ident != exclude_name:
                result[ident] = list(np.load(fname, allow_pickle=True))
    return result


def compute_accuracy(target_encs: list, other_encs_by_name: dict) -> float:
    """
    Leave-one-out accuracy for target_encs.

    A held-out encoding counts as correct when:
      1. At least one other encoding of the same identity is within LEARN_THRESHOLD
         (intra-class self-recognition), AND
      2. No other identity's encoding is strictly closer (inter-class separation).

    Returns a value in [0, 1].  Returns 0.0 when fewer than 2 encodings exist.
    """
    n = len(target_encs)
    if n < 2:
        return 0.0

    correct = 0
    for i, enc in enumerate(target_encs):
        same_class = [e for j, e in enumerate(target_encs) if j != i]
        dists_same = face_recognition.face_distance(same_class, enc)
        min_same = float(np.min(dists_same))

        # Must self-recognise within threshold
        if min_same >= LEARN_THRESHOLD:
            continue

        # Must not be beaten by another identity
        confused = False
        for other_encs in other_encs_by_name.values():
            if not other_encs:
                continue
            min_other = float(np.min(face_recognition.face_distance(other_encs, enc)))
            if min_other < min_same:   # another identity is closer → confusion
                confused = True
                break

        if not confused:
            correct += 1

    return correct / n

# ==================== INITIAL ACCURACY ====================

other_encs = _load_other_encodings(TARGET)
current_accuracy = compute_accuracy(target_encodings, other_encs)

# ==================== STATE ====================

cap = cv2.VideoCapture(0)
stable_start   = None
last_saved     = 0.0
session_learned = 0
flash_time     = 0.0

print(f"Target: {TARGET}  |  Target accuracy: {TARGET_ACCURACY*100:.0f}%")
print(f"Existing encodings: {len(target_encodings)}  |  Current accuracy: {current_accuracy*100:.1f}%")
if RECOGNIZE_ONLY:
    print("Mode: RECOGNIZE ONLY")

# ==================== MAIN LOOP ====================

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect on original frame; also try horizontally flipped to catch side profiles.
    locations = face_recognition.face_locations(rgb, number_of_times_to_upsample=1)
    if not locations:
        flipped   = cv2.flip(rgb, 1)
        w         = frame.shape[1]
        flip_locs = face_recognition.face_locations(flipped, number_of_times_to_upsample=1)
        # Mirror bounding-box x-coordinates back to original frame space
        locations = [(t, w - l, b, w - r) for (t, r, b, l) in flip_locs]

    encodings = face_recognition.face_encodings(rgb, locations)

    goal_reached = (
        len(target_encodings) >= MIN_FOR_GOAL
        and current_accuracy >= TARGET_ACCURACY
    )

    for (top, right, bottom, left), face_enc in zip(locations, encodings):

        # ----- RECOGNITION against all known identities -----
        if all_encodings:
            all_dists = face_recognition.face_distance(all_encodings, face_enc)
            best_idx  = int(np.argmin(all_dists))
            best_dist = float(all_dists[best_idx])
            recog_name = all_names[best_idx] if best_dist < RECOG_THRESHOLD else "Unknown"
        else:
            best_dist  = 1.0
            recog_name = "Unknown"

        if recog_name == TARGET:
            color = (0, 255, 0)          # green  — target identity
        elif recog_name == "Unknown":
            color = (0, 0, 255)          # red    — unknown
        else:
            color = (0, 165, 255)        # orange — other known identity

        # ----- LEARNING (skipped in recognize-only mode or when goal reached) -----
        if not RECOGNIZE_ONLY and not goal_reached and session_learned < MAX_SESSION:

            # Compute distance only against THIS identity's encodings
            if target_encodings:
                t_dists   = face_recognition.face_distance(target_encodings, face_enc)
                t_best    = float(np.min(t_dists))
                votes     = int(np.sum(t_dists < LEARN_THRESHOLD))
                ratio     = votes / len(t_dists)
            else:
                # No encodings yet — bootstrap: accept the very first face seen
                t_best = 0.0
                ratio  = 1.0

            is_bootstrap = len(target_encodings) < BOOTSTRAP_MIN
            ratio_ok     = True if is_bootstrap else ratio >= CONSENSUS_RATIO
            close_enough = t_best < LEARN_THRESHOLD

            if close_enough and ratio_ok:
                if stable_start is None:
                    stable_start = time.time()

                if time.time() - stable_start >= TEMPORAL_TIME:
                    if time.time() - last_saved > SAVE_INTERVAL:
                        path = f"{SAVE_DIR}/auto_{int(time.time())}.jpg"
                        cv2.imwrite(path, frame)

                        target_encodings.append(face_enc)
                        all_encodings.append(face_enc)
                        all_names.append(TARGET)

                        session_learned += 1
                        last_saved       = time.time()
                        flash_time       = time.time()

                        # Recompute accuracy after each new encoding
                        other_encs       = _load_other_encodings(TARGET)
                        current_accuracy = compute_accuracy(target_encodings, other_encs)
                        goal_reached     = (
                            len(target_encodings) >= MIN_FOR_GOAL
                            and current_accuracy >= TARGET_ACCURACY
                        )

                        print(
                            f"  +1 frame  encodings={len(target_encodings)}"
                            f"  accuracy={current_accuracy*100:.1f}%"
                            + ("  [GOAL REACHED]" if goal_reached else "")
                        )
            else:
                stable_start = None
        else:
            stable_start = None

        # ----- DRAW face box -----
        label = f"{recog_name}  {best_dist:.2f}"
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, label, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # ==================== UI OVERLAY ====================

    mode_str = (
        "RECOGNIZE ONLY" if RECOGNIZE_ONLY
        else ("DONE" if goal_reached
              else ("BOOTSTRAP" if len(target_encodings) < BOOTSTRAP_MIN
                    else "CONSENSUS"))
    )

    cv2.putText(frame,
                f"Target: {TARGET}   Mode: {mode_str}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    cv2.putText(frame,
                f"Encodings: {len(target_encodings)}   Session: {session_learned}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (200, 200, 200), 2)

    acc_color = (0, 255, 0) if goal_reached else (0, 165, 255)
    cv2.putText(frame,
                f"Accuracy: {current_accuracy*100:.1f}% / {TARGET_ACCURACY*100:.0f}%",
                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.72, acc_color, 2)

    if time.time() - flash_time < 0.6:
        cv2.putText(frame, "+1 GOOD FRAME",
                    (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

    if goal_reached and not RECOGNIZE_ONLY:
        cv2.putText(frame,
                    f"ACCURACY GOAL REACHED ({current_accuracy*100:.1f}%)",
                    (10, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow(f"Face Learning — {TARGET}", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==================== CLEANUP ====================

cap.release()
cv2.destroyAllWindows()

if not RECOGNIZE_ONLY:
    np.save(ENC_FILE, target_encodings)

print(f"\nSession complete.")
print(f"Learned this session : {session_learned}")
print(f"Total encodings      : {len(target_encodings)}")
print(f"Final accuracy       : {current_accuracy*100:.1f}%")
