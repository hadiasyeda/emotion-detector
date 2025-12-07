import cv2
import os
import numpy as np
from tensorflow.keras.models import load_model

EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

class EmotionModel:
    """
    Wrapper to load a Keras/TensorFlow .h5 emotion model.
    """
    def __init__(self, model_path: str = None):
        if model_path is None:
            model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "emotion_model.h5")
        self.model_path = os.path.abspath(model_path)
        self.model = None
        if os.path.exists(self.model_path):
            try:
                from tensorflow.keras.models import load_model
            except Exception:
                try:
                    from keras.models import load_model
                except Exception:
                    load_model = None
            if load_model:
                try:
                    self.model = load_model(self.model_path)
                except Exception as e:
                    print(f"Warning: Failed to load model: {e}")
        else:
            print(f"Warning: Model file not found at {self.model_path}")

    def predict(self, batch):
        """
        batch: numpy array shaped (N, H, W, C)
        returns: numpy predictions or None if model not loaded
        """
        if self.model is None:
            return None
        try:
            return self.model.predict(batch)
        except Exception as e:
            print(f"Warning: prediction failed: {e}")
            return None

    def predict_single(self, face):
        face = cv2.resize(face, (48, 48))
        face = face.astype("float") / 255.0
        face = np.reshape(face, (1, 48, 48, 1))
        predictions = self.model.predict(face)
        label = EMOTIONS[np.argmax(predictions)]
        confidence = float(np.max(predictions))
        return label, confidence
