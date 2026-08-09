"""
Dogs vs Cats - Streamlit app.

Run locally with:  streamlit run streamlit_app.py
"""

import os

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Look for the model next to this file, so it works from any folder
HERE = os.path.dirname(os.path.abspath(__file__))

# These three must match the notebook exactly, or the predictions will be wrong
MODEL_PATH = os.path.join(HERE, "dogs_vs_cats_best_model.keras")
IMG_SIZE = 224
THRESHOLD = 0.61          # tuned on the validation set (section 7 of the notebook)


@st.cache_resource        # load the model once, not on every upload
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()


def predict(img):
    """Return the probability that the photo is a dog."""
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = preprocess_input(np.expand_dims(np.array(img, dtype="float32"), axis=0))
    return float(model.predict(x, verbose=0)[0][0])


st.title("Dogs vs Cats Classifier")
st.caption(
    "MobileNetV2 fine-tuned on the Dogs vs Cats dataset - "
    "macro F1 = 0.9896 on the held-out test set (2,495 images)."
)

uploaded = st.file_uploader("Upload a photo of a cat or a dog", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, width=350)

    p_dog = predict(image)

    if p_dog >= THRESHOLD:
        st.success(f"### Dog  ({p_dog * 100:.1f}% confident)")
    else:
        st.success(f"### Cat  ({(1 - p_dog) * 100:.1f}% confident)")

    st.write("Probabilities")
    st.progress(p_dog, text=f"dog  {p_dog * 100:.1f}%")
    st.progress(1 - p_dog, text=f"cat  {(1 - p_dog) * 100:.1f}%")
