# Face Analyzer: Age, Gender & Emotion

Real-time webcam app that detects every face in view and shows each person's
estimated age, gender and emotion, using DeepFace and OpenCV.

## Setup

```bash
cd face_analyzer
python -m venv venv
# Windows:  venv\Scripts\activate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Use Python 3.9 to 3.11 for the smoothest TensorFlow install.

## Run

```bash
python app.py
```

Press **q** in the video window to quit. The first run downloads the model
weights (a few hundred MB), so it needs internet and takes a while.

## How it works

1. OpenCV opens the webcam and reads frames in a loop.
2. Every 5th frame, DeepFace detects faces (OpenCV detector) and predicts age,
   gender and emotion for each one.
3. `smooth_value` stabilises the output: age uses a rolling average, gender
   and emotion use the most common of the last 7 readings, so labels don't flicker.
4. A green box and label are drawn on each face; "No face detected" is shown
   in red when none are found.

## Troubleshooting

- **Camera not opening:** change `VideoCapture(0)` to `1` in `app.py`.
- **Keras / tf-keras errors:** make sure `tf-keras` is installed.
- **Slow:** raise `ANALYZE_EVERY_N_FRAMES` in `app.py`.
