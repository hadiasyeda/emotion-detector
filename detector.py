import cv2
import os
import numpy as np
import urllib.request
from .model_loader import EmotionModel

class FaceDetector:
    def __init__(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        local_cascade = os.path.abspath(os.path.join(script_dir, "..", "cascades", "haarcascade_frontalface_default.xml"))

        self.face_cascade = None

        def try_load(path):
            try:
                if not os.path.exists(path) or os.path.getsize(path) == 0:
                    return None
                cc = cv2.CascadeClassifier(path)
                if hasattr(cc, "empty") and cc.empty():
                    return None
                return cc
            except Exception:
                return None

        # 1) Try local cascade first
        self.face_cascade = try_load(local_cascade)

        # 2) Try OpenCV's built-in cascades
        if self.face_cascade is None:
            builtin = None
            try:
                builtin = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            except Exception:
                builtin = None
            if builtin:
                self.face_cascade = try_load(builtin)

        # 3) Try to download official cascade into local cascades folder
        if self.face_cascade is None:
            try:
                os.makedirs(os.path.dirname(local_cascade), exist_ok=True)
                url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
                # only download if file missing or empty
                need_download = (not os.path.exists(local_cascade)) or (os.path.getsize(local_cascade) < 200)
                if need_download:
                    urllib.request.urlretrieve(url, local_cascade)
                self.face_cascade = try_load(local_cascade)
            except Exception:
                self.face_cascade = None

        if self.face_cascade is None:
            raise RuntimeError(
                "Failed to load a valid Haar cascade for face detection.\n"
                "Make sure 'cascades/haarcascade_frontalface_default.xml' exists and is a valid file,\n"
                "or ensure OpenCV shipped cascades are available. If no internet, manually place the\n"
                "official file into the cascades/ folder from:\n"
                "https://github.com/opencv/opencv/tree/master/data/haarcascades"
            )

        # load model wrapper
        self.model = EmotionModel()
        # labels (adjust if your model uses different mapping)
        self.labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

    def detect_and_predict(self, frame):
        results = []
        if self.face_cascade is None:
            return results
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        except Exception:
            return results

        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
        if len(faces) == 0:
            return results

        rois = []
        rects = []
        for (x, y, w, h) in faces:
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(gray.shape[1], x + w), min(gray.shape[0], y + h)
            roi = gray[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            roi_resized = cv2.resize(roi, (48, 48), interpolation=cv2.INTER_AREA)
            roi_normalized = roi_resized.astype('float32') / 255.0
            roi_expanded = np.expand_dims(roi_normalized, axis=-1)
            rois.append(roi_expanded)
            rects.append((x1, y1, x2 - x1, y2 - y1))

        if not rois:
            return results

        batch = np.stack(rois, axis=0)
        preds = self.model.predict(batch)
        if preds is None:
            for (x, y, w, h) in rects:
                results.append((x, y, w, h, "Unknown", 0.0))
            return results

        for i, p in enumerate(preds):
            idx = int(np.argmax(p))
            conf = float(p[idx])
            label = self.labels[idx] if idx < len(self.labels) else f"Label{idx}"
            x, y, w, h = rects[i]
            results.append((x, y, w, h, label, conf))

        return results
# ...existing code...
import cv2
from threading import Thread
import time
import numpy as np

class VideoCamera:
    def __init__(self, camera_index=0):
        self.cap = None
        self.frame = None
        self.ret = False
        self.stopped = False
        self._open_camera(camera_index)
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera with index {camera_index}. Try different index or check camera permissions.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        time.sleep(0.5)  # warm up
        self.ret, self.frame = self.cap.read()
        Thread(target=self.update, daemon=True).start()

    def _open_camera(self, camera_index):
        # Try common backends on Windows first, fallback to CAP_ANY
        backends = []
        if hasattr(cv2, 'CAP_DSHOW'):
            backends.append(cv2.CAP_DSHOW)
        if hasattr(cv2, 'CAP_MSMF'):
            backends.append(cv2.CAP_MSMF)
        backends.append(cv2.CAP_ANY)
        for b in backends:
            try:
                if b == cv2.CAP_ANY:
                    cap = cv2.VideoCapture(camera_index)
                else:
                    cap = cv2.VideoCapture(camera_index, b)
                if cap.isOpened():
                    self.cap = cap
                    return
                else:
                    try:
                        cap.release()
                    except Exception:
                        pass
            except Exception:
                pass
        self.cap = None

    def update(self):
        while not self.stopped:
            if self.cap and self.cap.isOpened():
                self.ret, self.frame = self.cap.read()
                if not self.ret:
                    time.sleep(0.05)
            else:
                time.sleep(0.1)

    def get_frame(self):
        if self.ret and self.frame is not None:
            frame = cv2.resize(self.frame, (640, 480))
            ret, jpeg = cv2.imencode('.jpg', frame)
            if ret:
                return jpeg.tobytes()
        # placeholder image when camera/frame unavailable
        placeholder = np.zeros((480,640,3), dtype=np.uint8)
        cv2.putText(placeholder, "Camera unavailable", (18,250),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2, cv2.LINE_AA)
        ret, jpeg = cv2.imencode('.jpg', placeholder)
        if ret:
            return jpeg.tobytes()
        return None

    def __del__(self):
        self.stopped = True
        try:
            if self.cap and self.cap.isOpened():
                self.cap.release()
        except Exception:
            pass