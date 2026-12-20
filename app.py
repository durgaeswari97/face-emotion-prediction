import base64
import hashlib
import io
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Emotion Detection System", page_icon="🙂", layout="wide")

# ---------------------------------------------------------------- constants
EMOTIONS = ["angry", "disgust", "scared", "happy", "sad", "surprised", "neutral"]
MODEL_PATH = "models/_mini_XCEPTION.102-0.66.hdf5"
CASCADE_PATH = "haarcascade_files/haarcascade_frontalface_default.xml"
HISTORY_MAX = 20

BG = "#2c3e50"
FRAME_BG = "#34495e"
FG = "#ecf0f1"
EMOTION_COLORS = {
    "angry": "#e74c3c", "disgust": "#9b59b6", "scared": "#3498db",
    "happy": "#f1c40f", "sad": "#e67e22", "surprised": "#1abc9c",
    "neutral": "#95a5a6",
}
FONT = cv2.FONT_HERSHEY_SIMPLEX

st.markdown(
    f"""
<style>
.stApp {{ background-color:{BG}; color:{FG}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 5rem; max-width: 1400px; }}
.stApp label, .stApp p, .stApp span, .stApp li {{ color:{FG}; }}
button[data-baseweb="tab"] p {{ color:{FG}; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-color:#4a6278 !important; }}
div[data-testid="stFileUploaderDropzone"] p, div[data-testid="stFileUploaderDropzone"] span,
div[data-testid="stFileUploaderDropzone"] small {{ color:#31333f; }}
.app-title {{ text-align:center; color:#3498db; font-size:2.4rem; font-weight:700; margin:1.2rem 0 1.4rem 0; }}
.status {{ color:#f39c12; font-weight:700; font-size:1.05rem; padding-top:0.5rem; }}
.panel-title {{ color:{FG}; font-size:0.95rem; margin-bottom:0.3rem; opacity:0.9; }}
.infobar {{ background:{FRAME_BG}; border:2px solid #4a6278; border-radius:6px; padding:14px 22px;
            display:flex; flex-wrap:wrap; align-items:center; gap:34px; margin-top:12px; }}
.infobar .k {{ font-weight:700; color:{FG}; margin-right:8px; }}
.imgbox {{ background:black; padding:8px; border-radius:6px; text-align:center; }}
.imgbox img {{ max-width:100%; max-height:520px; }}
div.stButton > button {{ background:#9b59b6; color:white; border:none; font-weight:700; }}
div.stButton > button:hover {{ background:#8e44ad; color:white; }}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ helpers
def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def png_html(fig=None, array=None, wrapper_class=""):
    """Embed an image directly in the page (avoids Streamlit's media file server)."""
    buf = io.BytesIO()
    if fig is not None:
        fig.savefig(buf, format="png", dpi=100, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
    else:
        Image.fromarray(array).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    cls = f' class="{wrapper_class}"' if wrapper_class else ""
    return f'<div{cls}><img src="data:image/png;base64,{b64}" style="width:100%"></div>'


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


def annotate(frame, box, label, conf, color):
    """Same box + translucent label banner as the desktop app."""
    fX, fY, fW, fH = box
    out = frame.copy()
    cv2.rectangle(out, (fX, fY), (fX + fW, fY + fH), color, 3)
    y0 = fY - 40 if fY - 40 >= 0 else fY
    y1 = y0 + 40
    overlay = out.copy()
    cv2.rectangle(overlay, (fX, y0), (fX + fW, y1), color, -1)
    cv2.addWeighted(overlay, 0.7, out, 0.3, 0, out)
    text = f"{label.upper()} ({conf:.1f}%)"
    tw = cv2.getTextSize(text, FONT, 0.7, 2)[0][0]
    tx = max(0, fX + (fW - tw) // 2)
    cv2.putText(out, text, (tx, y1 - 10), FONT, 0.7, (255, 255, 255), 2)
    return out


def predict(image_rgb, detector, classifier):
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
        out = frame.copy()
        cv2.putText(out, "No face detected", (10, 30), FONT, 0.7, (255, 0, 0), 2)
        return out, None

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
    idx = int(np.argmax(preds))
    label = EMOTIONS[idx]
    out = annotate(frame, (fX, fY, fW, fH), label, preds[idx] * 100,
                   hex_to_rgb(EMOTION_COLORS[label]))
    return out, preds


def style_axes(ax):
    ax.set_facecolor("#2b2b2b")
    ax.tick_params(colors="white", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#777777")


def prob_fig(preds):
    fig, ax = plt.subplots(figsize=(8, 3.8), facecolor=FRAME_BG)
    style_axes(ax)
    x = np.arange(len(EMOTIONS))
    ax.set_xlabel("Emotions", color="white", fontsize=10)
    ax.set_ylabel("Probability", color="white", fontsize=10)
    ax.set_title("Current Emotion Probabilities", color="white", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(EMOTIONS, rotation=45, ha="right", color="white", fontsize=9)
    if preds is not None:
        colors = [EMOTION_COLORS[e] for e in EMOTIONS]
        bars = ax.bar(x, preds, color=colors, edgecolor="white", linewidth=1, alpha=0.8)
        top = int(np.argmax(preds))
        for i, (bar, val) in enumerate(zip(bars, preds)):
            ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.01, f"{val:.2f}",
                    ha="center", va="bottom", fontsize=8,
                    color="yellow" if i == top else "white",
                    fontweight="bold" if i == top else "normal")
    return fig


def history_fig(history):
    fig, ax = plt.subplots(figsize=(8, 3.2), facecolor=FRAME_BG)
    style_axes(ax)
    n = len(history)
    ax.set_xlabel("Capture #", color="white", fontsize=10)
    ax.set_ylabel("Emotion", color="white", fontsize=10)
    title = f"Emotion History (Last {n} Captures)" if n else f"Emotion History (Last {HISTORY_MAX} Captures)"
    ax.set_title(title, color="white", fontsize=12, fontweight="bold")
    ax.set_yticks(range(len(EMOTIONS)))
    ax.set_yticklabels(EMOTIONS, color="white", fontsize=9)
    ax.set_ylim(-0.5, len(EMOTIONS) - 0.5)
    if n:
        xs = list(range(1, n + 1))
        ax.scatter(xs, history, c=[EMOTION_COLORS[EMOTIONS[i]] for i in history],
                   s=100, alpha=0.8, edgecolors="white", linewidth=1, zorder=3)
        ax.plot(xs, history, color="white", alpha=0.5, linewidth=2, zorder=2)
        ax.set_xlim(0.5, n + 0.5)
        ax.set_xticks(range(1, n + 1, max(1, n // 5)))
        ax.grid(True, alpha=0.3, color="gray", linestyle="--")
    return fig


def info_bar_html(cur, count):
    if cur is not None and cur["preds"] is not None:
        idx = int(np.argmax(cur["preds"]))
        emo = EMOTIONS[idx].upper()
        color = EMOTION_COLORS[EMOTIONS[idx]]
        pct = cur["preds"][idx] * 100
        source = cur["source"]
    else:
        emo, color, pct = "None", "#3498db", 0.0
        source = cur["source"] if cur else "None"
    return (
        '<div class="infobar">'
        f'<div><span class="k">Capture Count:</span><span style="color:#f39c12;font-size:1.4rem;font-weight:700">{count}</span></div>'
        f'<div><span class="k">Detected Emotion:</span><span style="color:{color};font-size:1.8rem;font-weight:700">{emo}</span></div>'
        '<div style="display:flex;align-items:center"><span class="k">Confidence:</span>'
        f'<span style="color:#2ecc71;font-size:1.4rem;font-weight:700;margin-right:10px">{pct:.1f}%</span>'
        '<div style="width:200px;height:20px;background:#2c3e50"><div style="height:20px;'
        f'width:{pct * 2:.0f}px;background:#2ecc71"></div></div></div>'
        f'<div style="margin-left:auto;color:#f39c12">Source: {source}</div>'
        "</div>"
    )


# ---- UI ----
ss = st.session_state
ss.setdefault("history", [])
ss.setdefault("count", 0)
ss.setdefault("processed", set())
ss.setdefault("current", None)

st.markdown('<div class="app-title">Emotion Detection System</div>', unsafe_allow_html=True)

try:
    detector, classifier = load_models()
except Exception as e:
    st.error(f"Failed to load the model: {e}")
    st.stop()

top_l, top_r = st.columns([1, 4])
with top_l:
    clear = st.button("Clear Graph", use_container_width=True)
if clear:
    ss.history, ss.count, ss.current = [], 0, None

left, right = st.columns(2, gap="medium")

with left:
    with st.container(border=True):
        st.markdown('<div class="panel-title">Input Source</div>', unsafe_allow_html=True)
        tab_cam, tab_up = st.tabs(["Camera Feed", "Uploaded Image"])
        with tab_cam:
            cam_img = st.camera_input("Take a photo", label_visibility="collapsed")
        with tab_up:
            up_img = st.file_uploader("Select an image", type=["jpg", "jpeg", "png"],
                                      label_visibility="collapsed")

# process any new photo / upload
for name, f in (("Camera", cam_img), ("Uploaded image", up_img)):
    if f is None:
        continue
    key = hashlib.md5(f.getvalue()).hexdigest()
    if key in ss.processed:
        continue
    ss.processed.add(key)
    image = np.array(Image.open(f).convert("RGB"))
    out, preds = predict(image, detector, classifier)
    ss.current = {"img": out, "preds": preds, "source": name}
    if preds is not None:
        ss.count += 1
        ss.history.append(int(np.argmax(preds)))
        ss.history = ss.history[-HISTORY_MAX:]

cur = ss.current
with top_r:
    if cur is None:
        status = "Status: Waiting for a photo"
    elif cur["preds"] is None:
        status = "Status: No face detected"
    else:
        status = "Status: Photo captured - Analysis Complete"
    st.markdown(f'<div class="status">{status}</div>', unsafe_allow_html=True)

with left:
    if cur is not None:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Result</div>', unsafe_allow_html=True)
            st.markdown(png_html(array=cur["img"], wrapper_class="imgbox"), unsafe_allow_html=True)

with right:
    with st.container(border=True):
        st.markdown('<div class="panel-title">Emotion Probability Distribution</div>', unsafe_allow_html=True)
        st.markdown(png_html(fig=prob_fig(cur["preds"] if cur else None)), unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="panel-title">Emotion History Timeline</div>', unsafe_allow_html=True)
        st.markdown(png_html(fig=history_fig(ss.history)), unsafe_allow_html=True)

st.markdown(info_bar_html(cur, ss.count), unsafe_allow_html=True)