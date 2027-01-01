"""SignBridge AI - Flask web server.  Run:  python app.py"""
import os
import threading

import cv2
import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

from hand_utils import FEATURE_COUNT, MODEL_PATH, create_detector, extract_features

CONFIDENCE_THRESHOLD = 0.70  # raise for fewer wrong answers, lower if signs are often rejected

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # reject uploads over 2 MB

detector = create_detector()
detector_lock = threading.Lock()  # MediaPipe must handle one frame at a time
_cache = {"mtime": None, "bundle": None}


def load_model():
    """Return the trained model, or None. Reloads automatically after retraining.

    Only load model files you trained yourself: joblib files can run code.
    """
    try:
        mtime = os.path.getmtime(MODEL_PATH)
        if mtime != _cache["mtime"]:
            bundle = joblib.load(MODEL_PATH)
            if bundle["feature_count"] != FEATURE_COUNT:
                raise ValueError("Model is out of date. Run train_model.py again.")
            _cache.update(mtime=mtime, bundle=bundle)
    except FileNotFoundError:
        return None
    except Exception:
        app.logger.exception("Could not load the model")
        return None
    return _cache["bundle"]


def classify(bundle, features):
    """Return (label or None, confidence between 0 and 1)."""
    sample = features.reshape(1, -1)
    probabilities = bundle["model"].predict_proba(sample)[0]
    best = int(np.argmax(probabilities))
    label, confidence = str(bundle["model"].classes_[best]), float(probabilities[best])
    distance = float(bundle["neighbours"].kneighbors(sample)[0][0, 0])

    if label == "UNKNOWN" or confidence < CONFIDENCE_THRESHOLD or distance > bundle["max_distance"]:
        return None, confidence
    return label, confidence


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    bundle = load_model()
    labels = [] if bundle is None else [str(c) for c in bundle["model"].classes_ if c != "UNKNOWN"]
    return jsonify(model_ready=bundle is not None, gestures=labels)



@app.route("/api/predict", methods=["POST"])
def predict():
    """Receive one JPEG frame and return what was recognised."""
    app.logger.info("Prediction request received!")

    if request.mimetype != "image/jpeg":
        return jsonify(error="Send a JPEG image."), 415

    data = np.frombuffer(request.get_data(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None

    if image is None:
        app.logger.error("Could not decode incoming JPEG image")
        return jsonify(error="The image could not be read."), 400

    try:
        with detector_lock:
            features, hand_count, _ = extract_features(detector, image)

        app.logger.info("Incoming image dimensions: %s", image.shape)
        app.logger.info("Detected hands: %s", hand_count)

        if features is None:
            return jsonify(state="no_hand", label=None, confidence=0, hands=0)

        bundle = load_model()
        if bundle is None:
            return jsonify(state="no_model", label=None, confidence=0, hands=hand_count)

        label, confidence = classify(bundle, features)

        return jsonify(
            state="recognised" if label else "unknown",
            label=label,
            confidence=confidence,
            hands=hand_count
        )

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify(error="Prediction failed. Check the terminal."), 500


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Image is too large."), 413


if __name__ == "__main__":
    if load_model() is None:
        print("NOTE: no model yet. Hand detection works; run collect_data.py then train_model.py.")
    app.run(host="127.0.0.1", port=5000, debug=False)
