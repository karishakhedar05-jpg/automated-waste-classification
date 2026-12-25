
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "final_waste_classifier.onnx"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
IMAGE_PATH = BASE_DIR / "sample_images" / "test_waste_converted.jpg"

# Load class names
with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

# Load ONNX model
session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

# Preprocess image
def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.asarray(image, dtype=np.float32)
    image_array = image_array / 127.5 - 1.0

    return np.expand_dims(image_array, axis=0)


def predict(image_path):
    image_input = preprocess_image(image_path)

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    predictions = session.run(
        [output_name],
        {input_name: image_input}
    )[0][0]

    predicted_index = int(np.argmax(predictions))
    predicted_class = class_names[predicted_index]
    confidence = float(predictions[predicted_index]) * 100

    print("\n" + "=" * 45)
    print("AUTOMATED WASTE CLASSIFICATION")
    print("=" * 45)

    print("Image:", image_path.name)
    print("Predicted category:", predicted_class.upper())
    print(f"Confidence: {confidence:.2f}%")

    print("\nAll category scores:")

    for name, score in zip(class_names, predictions):
        print(f"{name.capitalize():12s}: {score * 100:.2f}%")

    print("=" * 45)


if __name__ == "__main__":
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    predict(IMAGE_PATH)
