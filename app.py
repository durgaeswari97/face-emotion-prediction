import base64
import io
import os

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Face Emotion Prediction", page_icon="🙂", layout="centered")

EMOTIONS = ["angry", "disgust", "scared", "happy", "sad", "surprised", "neutral"]
MODEL_PATH = "models/_mini_XCEPTION.102-0.66.hdf5"
CASCADE_PATH = "haarcascade_files/haarcascade_frontalface_default.xml"
BOX_COLORS = {
    "angry": (231, 76, 60), "disgust": (155, 89, 182), "scared": (52, 152, 219),
    "happy": (241, 196, 15), "sad": (230, 126, 34), "surprised": (26, 188, 156),
    "neutral": (149, 165, 166),
}


@st.cache_resource
def load_models():
    if os.path.exists(CASCADE_PATH):
        detector = cv2.CascadeClassifier(CASCADE_PATH)
    else:
        detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    classifier = load_model(MODEL_PATH, compile=False)
    return detector, classifier


def predict(image_rgb, detector, classifier):
    """Detect the largest face in the image and predict its emotion."""
    h, w = image_rgb.shape[:2]
    target_h = 480
    target_w = int(w * target_h / h)
    frame = cv2.resize(image_rgb, (target_w, target_h))
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    faces = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    if len(faces) == 0:
        return frame, None

    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
    fX, fY, fW, fH = faces[0]
    margin = int(0.1 * fW)
    fX = max(0, fX - margin)
    fY = max(0, fY - margin)
    fW = min(frame.shape[1] - fX, fW + 2 * margin)
    fH = min(frame.shape[0] - fY, fH + 2 * margin)

    roi = gray[fY:fY + fH, fX:fX + fW]
    roi = cv2.resize(roi, (64, 64))
    roi = roi.astype("float") / 255.0
    roi = np.expand_dims(roi, axis=0)
    roi = np.expand_dims(roi, axis=-1)

    preds = classifier.predict(roi, verbose=0)[0]
    label = EMOTIONS[int(np.argmax(preds))]
    color = BOX_COLORS[label]

    out = frame.copy()
    cv2.rectangle(out, (fX, fY), (fX + fW, fY + fH), color, 2)
    cv2.putText(out, f"{label} {preds.max() * 100:.0f}%", (fX, max(20, fY - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return out, preds


st.title("Face Emotion Prediction")
st.caption("Take a photo with your camera or upload an image.")

try:
    detector, classifier = load_models()
except Exception as e:
    st.error(f"Failed to load the model: {e}")
    st.stop()

tab_cam, tab_up = st.tabs(["Camera", "Upload Image"])
with tab_cam:
    cam_img = st.camera_input("Take a photo")
with tab_up:
    up_img = st.file_uploader("Select an image", type=["jpg", "jpeg", "png"])

source = cam_img or up_img
if source is not None:
    image = np.array(Image.open(source).convert("RGB"))
    result_img, preds = predict(image, detector, classifier)
    buf = io.BytesIO()
    Image.fromarray(result_img).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    st.markdown(
        f'<img src="data:image/png;base64,{b64}" style="width:100%;border-radius:8px;" alt="Result">',
        unsafe_allow_html=True,
    )
    st.caption("Result")

    if preds is None:
        st.warning("No face detected. Please try again in good lighting with your face clearly visible.")
    else:
        top = int(np.argmax(preds))
        st.subheader(f"Emotion: {EMOTIONS[top].upper()} ({preds[top] * 100:.1f}%)")
        st.bar_chart({"Probability": {e: float(p) for e, p in zip(EMOTIONS, preds)}})