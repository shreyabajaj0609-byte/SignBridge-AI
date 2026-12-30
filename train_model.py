"""Train a Random Forest on dataset/gestures.csv and save it to model/."""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import NearestNeighbors

from hand_utils import DATA_PATH, FEATURE_COUNT, FEATURE_NAMES, MODEL_PATH

MIN_SAMPLES = 30


def split_train_test(data):
    """Hold out whole recordings where possible.

    Neighbouring video frames are nearly identical, so mixing them randomly
    between train and test would make accuracy look far better than it is.
    """
    test_index, weak_labels = [], []
    for label, group in data.groupby("label"):
        sessions = list(group["session"].unique())
        if len(sessions) >= 2:
            test_index += list(group[group["session"] == sessions[-1]].index)
        else:
            weak_labels.append(label)
            test_index += list(group.index[-max(1, len(group) // 5):])
    test = data.loc[test_index]
    train = data.drop(test_index)
    return train, test, weak_labels


def new_forest():
    return RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")


def main():
    if not os.path.exists(DATA_PATH):
        sys.exit("No data found. First run:  python collect_data.py --label 1")

    data = pd.read_csv(DATA_PATH, dtype={"label": str, "session": str}, keep_default_na=False)
    if list(data.columns) != ["label", "session"] + FEATURE_NAMES:
        sys.exit("The CSV columns are wrong. Delete dataset/gestures.csv and collect again.")

    counts = data["label"].value_counts()
    print("Samples per gesture:\n" + counts.to_string())
    if len(counts) < 2:
        sys.exit("Collect at least 2 different gestures before training.")
    too_small = counts[counts < MIN_SAMPLES]
    if len(too_small):
        sys.exit(f"Need at least {MIN_SAMPLES} samples each. Too few: {list(too_small.index)}")

    train, test, weak_labels = split_train_test(data)
    x_train, y_train = train[FEATURE_NAMES].to_numpy(np.float32), train["label"]
    x_test, y_test = test[FEATURE_NAMES].to_numpy(np.float32), test["label"]
    assert x_train.shape[1] == FEATURE_COUNT

    model = new_forest().fit(x_train, y_train)
    predicted = model.predict(x_test)

    print(f"\nTest accuracy: {accuracy_score(y_test, predicted):.1%} on {len(test)} held-out samples")
    print(classification_report(y_test, predicted, zero_division=0))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(confusion_matrix(y_test, predicted, labels=model.classes_),
                       index=model.classes_, columns=model.classes_).to_string())
    if weak_labels:
        print(f"\nWARNING: only one recording for {weak_labels}. Accuracy is probably optimistic."
              "\nRun collect_data.py again for these, then retrain.")

    # "Unknown" check: a live pose far from every training sample is rejected.
    nearest = NearestNeighbors(n_neighbors=1).fit(x_train)
    distances = nearest.kneighbors(x_test)[0][:, 0]
    max_distance = float(np.clip(np.percentile(distances, 95) * 1.5, 0.8, 2.5))

    # Accuracy was measured above; the saved model learns from all the data.
    x_all = data[FEATURE_NAMES].to_numpy(np.float32)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({
        "model": new_forest().fit(x_all, data["label"]),
        "neighbours": NearestNeighbors(n_neighbors=1).fit(x_all),
        "max_distance": max_distance,
        "feature_count": FEATURE_COUNT,
    }, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
