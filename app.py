
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import gdown
import os

# Model configuration
MODEL_PATH = "final_dr_model.keras"
MODEL_URL = "https://drive.google.com/uc?export=download&id=14hGLy9qvdPb5_XMYvD0yLmM9biRJwM_C"

IMG_SIZE = 224
CLASS_NAMES = ["DR", "No_DR"]

# Page configuration
st.set_page_config(
    page_title="Diabetic Retinopathy Detection",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Diabetic Retinopathy Detection")
st.write("Upload a retinal fundus image to check for diabetic retinopathy.")

# Download and load trained model
@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading trained model..."):

            output = gdown.download(
                MODEL_URL,
                MODEL_PATH,
                quiet=False
            )

        if output is None or not os.path.exists(MODEL_PATH):
            raise RuntimeError(
                "Model download failed. Check your Google Drive link and permissions."
            )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# Load model
try:
    model = load_model()
    st.success("Trained model loaded successfully!")

except Exception as e:
    st.error("Unable to load the trained model.")
    st.exception(e)
    st.stop()


# Prediction function
def predict(image):

    image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))

    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    prediction = model.predict(image_array, verbose=0)

    predicted_index = int(np.argmax(prediction[0]))
    confidence = float(np.max(prediction[0]))

    return CLASS_NAMES[predicted_index], confidence


# Image uploader
uploaded_file = st.file_uploader(
    "Upload retinal image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Retinal Image",
        use_container_width=True
    )

    if st.button("Predict", type="primary"):

        with st.spinner("Analyzing retinal image..."):
            result, confidence = predict(image)

        st.subheader("Prediction Result")

        if result == "DR":
            st.error("⚠️ Diabetic Retinopathy Detected")
        else:
            st.success("✅ No Diabetic Retinopathy Detected")

        st.write(f"Confidence: {confidence * 100:.2f}%")


# Medical disclaimer
st.warning(
    "⚠️ This application is for educational purposes only "
    "and is not a substitute for professional medical diagnosis."
)
