# SignBridge AI – Indian Sign Language to Text

A web app that recognises a small set of **static** Indian Sign Language (ISL) signs
from a webcam and turns them into text and speech.

> It does **not** recognise complete ISL: no moving signs, grammar or facial expressions.

## Features
Live webcam · one- and two-hand detection · Random Forest classifier · confidence score ·
unknown-sign rejection · sentence builder · delete/clear · text-to-speech · responsive UI

## Architecture
```
Browser (webcam) --JPEG frame--> Flask (app.py) --> MediaPipe landmarks
      ^                                              |  130 features (hand_utils.py)
      +------- sign + confidence <-- Random Forest <-+

collect_data.py --> dataset/gestures.csv --> train_model.py --> model/gesture_model.joblib
```

## Quick start
Needs **Python 3.10, 3.11 or 3.12** (64-bit), a webcam and Chrome, Edge or Firefox.

Windows (PowerShell):
```
py -3.12 -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python collect_data.py --label 1
```
macOS / Linux:
```
python3.12 -m venv venv
venv/bin/python -m pip install -r requirements.txt
venv/bin/python collect_data.py --label 1
```
Then collect more signs, train and run (on Windows use `venv\Scripts\python`):
```
venv/bin/python train_model.py
venv/bin/python app.py
```
Open http://127.0.0.1:5000. Full steps are in [docs/GUIDE.md](docs/GUIDE.md).

## Screenshots
![Home page](docs/screenshots/home.png)

## Privacy
Frames go only to your local Flask server and are not saved. The CSV holds landmark
numbers, not photos.

## Future improvements
More signs from more signers · moving signs (sequence model) · face and body landmarks ·
Indian-language output · on-device inference · testing with Deaf ISL users

## Licence
MIT
