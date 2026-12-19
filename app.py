"""Real-time multi-face Age, Gender & Emotion detection using DeepFace + OpenCV.

The slow AI analysis runs in a background thread, so the video stays smooth.
Press 'q' in the video window to quit.
"""
import os

# Must be set before TensorFlow/DeepFace is imported (needed for TF >= 2.16).
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide noisy TensorFlow logs

import threading
import time

import cv2
import numpy as np
from deepface import DeepFace

WINDOW_NAME = "Multi-Face Age, Gender & Emotion Detection"
ANALYSIS_WIDTH = 480      # frames are shrunk to this width before analysis (faster)
SMOOTHING_WINDOW = 7      # how many past readings to average/vote over
MAX_FACES = 10            # history slots kept (one per face index)


def smooth_value(buff, new_val, maxlen=SMOOTHING_WINDOW):
    """Stabilise a noisy reading.

    Numbers (age) -> rolling mean. Strings (gender/emotion) -> most common value.
    """
    buff.append(new_val)
    if len(buff) > maxlen:
        buff.pop(0)
    if isinstance(new_val, (int, float, np.integer, np.floating)):
        return int(np.mean(buff))
    return max(set(buff), key=buff.count)


class Analyzer(threading.Thread):
    """Background worker: takes the newest camera frame, analyses it, stores labels."""

    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.frame = None          # newest frame from the camera
        self.faces = []            # latest results: (x, y, w, h, age, gender, emotion)
        self.ready = False         # becomes True after the first analysis finishes
        self.running = True
        self.histories = [{"age": [], "gender": [], "emotion": []}
                          for _ in range(MAX_FACES)]
        self._last_error = None

    def submit(self, frame):
        with self.lock:
            self.frame = frame

    def snapshot(self):
        with self.lock:
            return self.ready, list(self.faces)

    def run(self):
        while self.running:
            with self.lock:
                frame, self.frame = self.frame, None
            if frame is None:
                time.sleep(0.01)
                continue
            try:
                faces = self._analyze(frame)
                self._last_error = None
            except Exception as e:                     # keep running, print once
                if str(e) != self._last_error:
                    print(f"Analysis error: {e}")
                    self._last_error = str(e)
                faces = []
            with self.lock:
                self.faces = faces
                self.ready = True

    def _analyze(self, frame):
        h0, w0 = frame.shape[:2]
        scale = ANALYSIS_WIDTH / w0 if w0 > ANALYSIS_WIDTH else 1.0
        small = cv2.resize(frame, None, fx=scale, fy=scale) if scale != 1.0 else frame
        sh, sw = small.shape[:2]

        results = DeepFace.analyze(
            small,
            actions=["age", "gender", "emotion"],
            detector_backend="opencv",
            enforce_detection=False,   # don't raise when no face is found
            silent=True,
        )
        if not isinstance(results, list):
            results = [results]

        faces = []
        for i, face in enumerate(results[:MAX_FACES]):
            r = face["region"]
            # With enforce_detection=False, "no face" comes back as a box that
            # covers (almost) the whole image. Skip those.
            if r["w"] >= 0.95 * sw and r["h"] >= 0.95 * sh:
                continue
            hist = self.histories[i]
            age = smooth_value(hist["age"], face.get("age", 0))
            gender = smooth_value(hist["gender"], face.get("dominant_gender", "?"))
            emotion = smooth_value(hist["emotion"], face.get("dominant_emotion", "?"))
            # Convert the box back to the full-size frame
            x, y = int(r["x"] / scale), int(r["y"] / scale)
            w, h = int(r["w"] / scale), int(r["h"] / scale)
            faces.append((x, y, w, h, age, gender, emotion))
        return faces


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    worker = Analyzer()
    worker.start()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            worker.submit(frame.copy())
            ready, faces = worker.snapshot()

            if not ready:
                cv2.putText(frame, "Loading models, please wait...", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            elif faces:
                for x, y, w, h, age, gender, emotion in faces:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    text = f"Age: {age}, Gender: {gender}, Emotion: {emotion}"
                    cv2.putText(frame, text, (x, max(y - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "No face detected", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        worker.running = False
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
