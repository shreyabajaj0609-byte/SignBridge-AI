"""Shared hand-detection code.

collect_data.py, train_model.py and app.py all use this file, so the numbers
the model is trained on are built exactly the same way as the live ones.
"""
import os

import mediapipe as mp
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "gestures.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "gesture_model.joblib")

# hand 1 (21 points x 3) + hand 2 (21 x 3) + offset between hands (3) + two-hand flag (1)
FEATURE_COUNT = 130
FEATURE_NAMES = [f"f{i}" for i in range(FEATURE_COUNT)]


def create_detector():
    """Create a MediaPipe detector that finds up to two hands in a single image."""
    return mp.solutions.hands.Hands(
        static_image_mode=True,       # treat every frame independently
        max_num_hands=2,              # many ISL signs need both hands
        min_detection_confidence=0.6,
    )


def _normalise(points):
    """Move the wrist to (0, 0, 0) and scale so hand size/distance does not matter."""
    centred = points - points[0]
    size = np.linalg.norm(centred, axis=1).max()
    if size < 1e-6:
        size = 1e-6
    return (centred / size).flatten(), size


def features_from_hands(hands):
    """Turn a list of (21 x 3 array, "Left"/"Right") into 130 numbers."""
    features = np.zeros(FEATURE_COUNT, dtype=np.float32)

    if len(hands) == 1:
        points, side = hands[0]
        points = points.copy()
        # Mirror one side so a one-handed sign works with either hand.
        if side == "Left":
            points[:, 0] = -points[:, 0]
        features[0:63], _ = _normalise(points)
    else:
        # Two hands: order them left-to-right in the image.
        first, second = sorted((h[0] for h in hands[:2]), key=lambda p: p[0, 0])
        features[0:63], size1 = _normalise(first)
        features[63:126], size2 = _normalise(second)
        features[126:129] = (second[0] - first[0]) / max(size1, size2)
        features[129] = 1.0

    return features


def extract_features(detector, bgr_image):
    """Return (features, number_of_hands, mediapipe_landmarks).

    features is None when no hand is visible.
    """
    height, width = bgr_image.shape[:2]
    rgb = bgr_image[:, :, ::-1].copy()  # OpenCV uses BGR, MediaPipe wants RGB
    result = detector.process(rgb)

    if not result.multi_hand_landmarks:
        return None, 0, []

    hands = []
    for landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
        # Convert to pixel units so different camera shapes give the same result.
        points = np.array(
            [[p.x * width, p.y * height, p.z * width] for p in landmarks.landmark],
            dtype=np.float32,
        )
        hands.append((points, handedness.classification[0].label))

    return features_from_hands(hands), len(hands), result.multi_hand_landmarks
