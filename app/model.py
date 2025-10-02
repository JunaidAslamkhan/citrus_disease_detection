import json
import cv2
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input




MODEL_PATH = r"D:\citrus_disease\model\mobilenetv2_best.keras"
LABELS_PATH = r"D:\citrus_disease\model\labels.json"
IMG_SIZE = (224, 224)

model = None
class_names = []


def load_resources():
    """Load model and class names into memory once."""
    global model, class_names
    if model is None:
        try:
            model = tf.keras.models.load_model(MODEL_PATH)
        except Exception as e:
            raise RuntimeError(f"Failed to load model from {MODEL_PATH}: {e}")

        try:
            with open(LABELS_PATH, "r") as f:
                class_names = json.load(f)
        except Exception as e:
            raise RuntimeError(f"Failed to load labels from {LABELS_PATH}: {e}")
        print("✅ Model loaded into memory")

    if not class_names:
        with open(LABELS_PATH, "r") as f:
            class_dict = json.load(f)
        sorted_keys = sorted(class_dict.keys(), key=int)
        class_names.extend([class_dict[k] for k in sorted_keys])
        print("✅ Class names loaded into memory")


def predict_image(image_path: str) -> dict:
    """
    Takes a file path, returns prediction result as an object:
    {
        "label": str,
        "confidence": float
    }
    """
    load_resources()
    print("i'm going to break it",image_path)
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Preprocess
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    img_array = preprocess_input(img.astype(np.float32))
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    predictions = model.predict(img_array)
    pred_index = int(np.argmax(predictions))
    confidence = float(np.max(predictions))

    predicted_class = class_names[pred_index]

    print(predicted_class,confidence)
    return {
        "label": predicted_class,
        "confidence": confidence
}