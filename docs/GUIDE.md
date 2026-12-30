# SignBridge AI – Complete Guide

In every command below, `python` means `venv\Scripts\python` (Windows) or
`venv/bin/python` (macOS/Linux). Run commands inside the SignBridge-AI folder.

## 1. Architecture and files
| File | What it does |
|---|---|
| `hand_utils.py` | Shared: detects hands, turns landmarks into 130 numbers |
| `collect_data.py` | Records labelled samples from your webcam into a CSV |
| `train_model.py` | Tests and saves a Random Forest |
| `app.py` | Flask server: page, `/api/status`, `/api/predict` |
| `templates/index.html` | Page structure |
| `static/css/style.css` | Colours, layout, mobile rules |
| `static/js/script.js` | Camera, sending frames, sentence, speech |
| `requirements.txt` | Python packages |

`hand_utils.py` is one extra file beyond the original plan, so that collection and
live prediction can never compute features differently.

### Important code, explained
- **Landmarks:** MediaPipe gives 21 (x, y, z) points per hand.
- **`_normalise`:** subtracts the wrist and divides by hand size, so position and
  distance from the camera matter much less.
- **`features_from_hands`:** 63 numbers per hand, 3 for the gap between hands, 1 two-hand flag.
  A lone left hand is mirrored so either hand works.
- **`split_train_test`:** tests on a separate recording, not on near-duplicate frames.
- **`classify`:** shows "Unknown" if confidence is below 70% or the pose is far from all training data.
- **`processFrames`:** sends one frame, waits for the answer, then sends the next.
- **`handleResult`:** types a sign only after it is steady for 1 second.

## 2. Install
```
py -3.12 -m venv venv                              (Windows)
python3.12 -m venv venv                            (macOS/Linux)
python -m pip install -r requirements.txt
python -c "import mediapipe, cv2, flask, sklearn; print('OK')"
```
Expected last line: `OK` (warnings above it are normal).

## 3. Collect data
Starter set: `1 2 3 4 5 C`. **Check each handshape in the official ISLRTC dictionary
(https://islrtc.nic.in) or with an ISL user before recording.** The label is only the
text shown; the model learns whatever shape you record.

```
python collect_data.py --label 1
```
A camera window opens. Click it, hold the sign, press **SPACE**. It records 100 samples
(about 15–30 seconds), then prints `Saved 100 samples for '1' ...`.
While recording, move slightly: nearer, farther, small rotations.

Repeat for every label. **Then do a second round for every label**, ideally after
changing place or lighting, or with another person. The second round becomes the test set.

Also record random poses that are *not* signs, twice:
```
python collect_data.py --label UNKNOWN
```
To add a sign later, just collect it with a new label and retrain. No code changes.
Labels of one character join into words; longer labels are added as separate words.
Only use static signs.

## 4. Train
```
python train_model.py
```
Expected: samples per gesture, `Test accuracy: …`, a report, a confusion matrix and
`Model saved to …`. The number depends on your data. If two signs are confused,
record more of both.

## 5. Run
```
python app.py
```
Expected: `Running on http://127.0.0.1:5000`. Open it, press Start Camera, allow access.
Stop the server with Ctrl+C.

Phones: the layout is responsive, but phone browsers allow the camera only over HTTPS.
For the demo use the laptop; a public deployment needs HTTPS and request limits.

## 6. Test checklist
| Try | Expect |
|---|---|
| No hand | "No hand detected" |
| Trained sign held 1 s | Added once |
| Remove hand, sign again | Added again |
| Random pose | Usually "Unknown" (not guaranteed) |
| Clear / Delete Last Word / Text-to-Speech | Work as named |
| Stop Camera | Camera light goes off |
| Run before training | Page says no model; hand detection still works |
| Another person signs | Note how often it is right |

## 7. Debugging
| Error | Fix |
|---|---|
| `No matching distribution found for mediapipe` | Use 64-bit Python 3.10–3.12 and recreate `venv` |
| `ModuleNotFoundError` | Use the venv's python, reinstall requirements |
| Webcam will not open | Close Zoom/Teams/browser tab; try `--camera 1`; check OS camera permission |
| Port 5000 in use (common on macOS) | Change `port=5000` to `port=5050` in `app.py` |
| Mostly "Unknown" | Record more varied data; or lower `CONFIDENCE_THRESHOLD` |

## 8. Publish to GitHub
Create an empty public repository on github.com (no README or licence), then:
```
git init
git add .
git status          (check: no venv, CSV or joblib files)
git commit -m "Initial SignBridge AI prototype"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/SignBridge-AI.git
git push -u origin main
```

## 9. Demo video script (about 2.5 minutes)
| Time | Show | Say |
|---|---|---|
| 0:00 | Landing page | "Many Deaf and speech-impaired people struggle to be understood. SignBridge AI is a small open-source step: selected static ISL signs to text and speech." |
| 0:25 | Start camera | "The browser sends frames to a Flask server on this laptop." |
| 0:40 | Sign 1, 2, 3, C | "MediaPipe finds 21 points on each hand and a Random Forest classifies them. A sign is typed after one steady second." |
| 1:20 | Random pose, no hand | "When unsure it says Unknown instead of guessing." |
| 1:35 | Delete, clear, speak | "Users can edit the sentence and have it spoken." |
| 1:55 | Terminal / code | "I collected the data myself. Held-out accuracy was [your real number] with [number] signers." |
| 2:15 | About section | "It handles only a few static signs. Next: moving signs, more signers and feedback from Deaf users. Thank you." |

## 10. Interview questions
1. **Why landmarks, not images?** Far fewer numbers, less data needed, less affected by background and skin tone, fast on a CPU. Detection can still fail in poor light.
2. **Why Random Forest?** Works well on small tabular data, trains in seconds, gives class probabilities.
3. **How is it normalised?** Wrist at origin, divided by hand size.
4. **Is it rotation invariant?** No. Orientation can carry meaning, so vary it slightly while recording.
5. **How do you handle unknown signs?** Confidence threshold, nearest-neighbour distance and an optional UNKNOWN class. None is perfect.
6. **Does confidence mean probability of being right?** Not exactly. It is the share of the trees' votes (averaged leaf probabilities).
7. **Why not split frames randomly?** Near-identical frames would leak into the test set.
8. **What does your accuracy prove?** Only performance on these signs, signers and conditions.
9. **Why can't it do moving signs?** It classifies one frame; motion needs a sequence model.
10. **Why is there a lock in Flask?** One MediaPipe detector is shared, so requests take turns.
11. **Privacy?** Frames are processed locally and not stored.
12. **How would you scale it?** Run detection in the browser, use HTTPS, add rate limits, gather consented data from many signers.
