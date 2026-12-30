"""Record hand-landmark samples for one gesture using your webcam.

Example:  python collect_data.py --label 1
Keys (click the video window first):  SPACE = record / pause,  Q = quit
"""
import argparse
import csv
import os
import sys
import time

import cv2
import mediapipe as mp

from hand_utils import DATA_PATH, FEATURE_NAMES, create_detector, extract_features


def main():
    parser = argparse.ArgumentParser(description="Collect gesture samples")
    parser.add_argument("--label", required=True, help='Text for this sign, e.g. 1, C, or UNKNOWN')
    parser.add_argument("--samples", type=int, default=100, help="Samples to record in this session")
    parser.add_argument("--camera", type=int, default=0, help="Webcam number (try 1 if 0 fails)")
    args = parser.parse_args()

    label = args.label.strip().upper()
    if not label:
        sys.exit("The label cannot be empty.")

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        sys.exit("Could not open the webcam. Close other apps using it, or try --camera 1.")

    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    new_file = not os.path.exists(DATA_PATH) or os.path.getsize(DATA_PATH) == 0
    session = f"{label}-{int(time.time())}"  # lets training test on a separate recording
    saved, recording, last_saved = 0, False, 0.0

    with create_detector() as detector, open(DATA_PATH, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if new_file:
            writer.writerow(["label", "session"] + FEATURE_NAMES)

        while saved < args.samples:
            ok, frame = camera.read()
            if not ok:
                print("Could not read from the webcam.")
                break

            # Detect on the ORIGINAL frame (same as the website does).
            features, _, hands = extract_features(detector, frame)

            if recording and features is not None and time.time() - last_saved >= 0.15:
                writer.writerow([label, session] + [f"{v:.6f}" for v in features])
                saved += 1
                last_saved = time.time()

            for hand in hands:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, hand, mp.solutions.hands.HAND_CONNECTIONS)

            view = cv2.flip(frame, 1)  # mirrored preview feels natural
            status = "RECORDING" if recording else "PAUSED - press SPACE"
            if features is None:
                status += " (no hand)"
            cv2.putText(view, f"{label}: {saved}/{args.samples}  {status}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 160), 2)
            cv2.imshow("SignBridge AI - data collection", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                recording = not recording
            elif key == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} samples for '{label}' to {DATA_PATH}")


if __name__ == "__main__":
    main()
