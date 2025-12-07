import cv2

class CameraStream:
    def __init__(self):
        # Use DSHOW for Windows stability
        self.cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    def get_frame(self):
        ret, frame = self.cam.read()
        if not ret:
            return None

        ret, jpeg = cv2.imencode(".jpg", frame)
        return jpeg.tobytes()
