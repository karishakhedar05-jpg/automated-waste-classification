
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pillow_avif
import streamlit as st
from PIL import Image, UnidentifiedImageError


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "final_waste_classifier.onnx"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"

IMAGE_SIZE = (224, 224)

st.set_page_config(
    page_title="Automated Waste Classification",
    page_icon="♻️",
    layout="wide"
)


# --------------------------------------------------
# LOAD MODEL AND CLASS NAMES
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"ONNX model not found: {MODEL_PATH}"
        )

    return ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )


@st.cache_data
def load_class_names():
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_NAMES_PATH}"
        )

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Match the training preprocessing
    image_array = image_array / 127.5 - 1.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict_image(session, image, class_names):
    input_data = preprocess_image(image)

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    predictions = session.run(
        [output_name],
        {input_name: input_data}
    )[0][0]

    predicted_index = int(np.argmax(predictions))

    predicted_class = class_names[predicted_index]

    confidence = float(
        predictions[predicted_index]
    ) * 100

    return predicted_class, confidence, predictions


# --------------------------------------------------
# MAIN INTERFACE
# --------------------------------------------------

st.title("♻️ Automated Waste Classification")

st.markdown(
    """
    Upload an image of a waste item to classify it into one
    of six categories using a fine-tuned MobileNetV2 model.
    """
)

st.divider()

# Load application resources
try:
    session = load_model()
    class_names = load_class_names()

    st.success("Classification model loaded successfully.")

except Exception as error:
    st.error(f"Unable to load the classification model: {error}")
    st.stop()


# Upload image
uploaded_file = st.file_uploader(
    "Upload a waste image",
    type=["jpg", "jpeg", "png", "avif"],
    help="Supported formats: JPG, JPEG, PNG and AVIF."
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file)
        image.load()
        image = image.convert("RGB")

        left, right = st.columns(2)

        with left:
            st.subheader("Uploaded Image")
            st.image(
                image,
                caption=uploaded_file.name,
                use_container_width=True
            )

        with right:
            st.subheader("Classification Result")

            with st.spinner("Analyzing image..."):
                predicted_class, confidence, predictions = (
                    predict_image(
                        session,
                        image,
                        class_names
                    )
                )

            st.success(
                f"Predicted Category: {predicted_class.upper()}"
            )

            st.metric(
                label="Prediction Score",
                value=f"{confidence:.2f}%"
            )

            st.progress(
                float(confidence / 100)
            )

        st.divider()

        st.subheader("Category Scores")

        for name, score in zip(class_names, predictions):

            percentage = float(score) * 100

            st.write(
                f"**{name.capitalize()}** — {percentage:.2f}%"
            )

            st.progress(
                float(np.clip(score, 0.0, 1.0))
            )

        st.info(
            "Note: The model predicts one category per image. "
            "Mixed-waste scenes and unfamiliar objects may be "
            "misclassified. Prediction scores are not guarantees."
        )

    except (UnidentifiedImageError, OSError):
        st.error(
            "The uploaded file could not be read as an image. "
            "Please upload a valid JPG, PNG or AVIF image."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")

else:
    st.info(
        "Please upload an image to start waste classification."
    )


# --------------------------------------------------
# PROJECT INFORMATION
# --------------------------------------------------

st.divider()

with st.expander("About this project"):

    st.markdown(
        """
        **Project:** Automated Waste Classification

        **Domain:** Sustainability

        **Deep Learning Model:** MobileNetV2

        **Approach:** Transfer Learning and Fine-tuning

        **Inference Engine:** ONNX Runtime

        **Input Size:** 224 × 224 pixels

        **Waste Categories:**
        - Cardboard
        - Glass
        - Metal
        - Paper
        - Plastic
        - Trash

        **Held-out Test Accuracy:** 87.01%

        **Test Dataset:** 431 images

        The model was trained using the Garbage Classification
        dataset and converted from Keras to ONNX for local
        inference.
        """
    )
