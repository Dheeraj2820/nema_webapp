import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import base64
import pandas as pd


# ---------------- BACKGROUND IMAGE ---------------- #
def set_bg(img_file):
    """
    Sets a fixed background image for the Streamlit app using base64 encoding.
    """
    with open(img_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    # Inject background styling into Streamlit app
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/webp;base64,{encoded}");
            background-size: cover;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


# Apply background image
set_bg("bg.webp")


# ---------------- LOAD YOLO MODEL ---------------- #
@st.cache_resource
def load_model():
    """
    Loads and caches the YOLO model to avoid reloading it on every app refresh.
    """
    return YOLO("best.pt")


# Initialize model
model = load_model()


# ---------------- PAGE TITLE + DESCRIPTION ---------------- #
st.markdown("<h1 style='text-align:left;'>🪱 Nematode Detection App</h1>", unsafe_allow_html=True)

st.markdown(
    """
    <p style="text-align:left; font-size:16px; max-width:650px;">
    Upload a microscope image and this application will automatically detect nematodes,<br>
    draw bounding boxes, and return their size and detection confidence using an AI-powered model.<br>
    Designed for biological research, labs, and field diagnostics.
    </p>
    """,
    unsafe_allow_html=True
)


# ---------------- FILE UPLOAD ---------------- #
uploaded_file = st.file_uploader("📤 Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Convert uploaded image to OpenCV (BGR) format
    img = Image.open(uploaded_file)
    img_array = np.array(img)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    # ---------------- RUN YOLO INFERENCE ---------------- #
    results = model(img_bgr, imgsz=640)[0]
    boxes = results.boxes.xyxy.cpu().numpy()  # Bounding box coordinates
    scores = results.boxes.conf.cpu().numpy()  # Confidence scores

    detection_data = []  # Store bounding box details

    # ---------------- DRAW BOXES + LABELS ---------------- #
    h, w, _ = img_bgr.shape
    base_scale = max(0.4, min(0.9, w / 1200))  # Dynamic scale for text and boxes
    pad = int(6 * base_scale)
    thickness_box = max(1, int(2 * base_scale))
    thickness_text = max(1, int(1 * base_scale))

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.astype(int)
        width_px, height_px = x2 - x1, y2 - y1
        conf = scores[i] * 100  # Convert to percentage
        label = f"W:{width_px}px | H:{height_px}px | {conf:.1f}%"

        # Draw bounding box (green)
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), thickness_box)

        # Compute text size and adjust scaling
        fs = 0.5 * base_scale
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, thickness_text)

        # Prevent overflow if label too long
        max_text_width = max(10, (x2 - x1) - 2 * pad)
        if tw > max_text_width:
            shrink_ratio = max_text_width / (tw + 1e-6)
            fs = max(0.3, fs * shrink_ratio)
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, thickness_text)

        # Position text safely within bounding box
        tx = x1 + pad
        ty = y1 + pad + th
        if ty + baseline > y2 - pad:
            ty = max(y1 + pad + th, y2 - pad - baseline)

        # Add label text (red)
        cv2.putText(
            img_bgr, label, (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX, fs,
            (0, 0, 255), thickness_text, cv2.LINE_AA
        )

        # Record detection details
        detection_data.append([i + 1, width_px, height_px, f"{conf:.2f}%"])

    # Convert back to RGB for Streamlit display
    output_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # ---------------- DISPLAY DETECTION RESULTS ---------------- #
    st.markdown(
        """
        <div style="background: rgba(255,255,255,0.85); padding: 15px;
                    border-radius: 10px; border:1px solid #ccc; margin-top:20px;">
            <h3 style="text-align:left;">🔍 Detection Results</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Display processed image in centered layout
    st.subheader("🖼️ Processed Image")

    st.markdown(
        """
        <style>
        .img-box {
            max-height: 90vh;
            padding: 20px;
            border: 2px solid #ffffffaa;
            border-radius: 12px;
            background-color: #ffffffdd;
            box-shadow: 0 4px 12px rgba(0,0,0,0.2);
            width: 95%;
            margin-left: auto;
            margin-right: auto;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<div class='img-box'>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 4, 1])
    with col2:
        st.image(output_img, caption=uploaded_file.name, width='stretch')
    st.markdown("</div>", unsafe_allow_html=True)

    # ---------------- DISPLAY DETECTION TABLE ---------------- #
    df = pd.DataFrame(detection_data, columns=["ID", "Width (px)", "Height (px)", "Confidence"])
    st.subheader("📊 Detection Details")
    st.dataframe(df, width='stretch')

else:
    # Prompt user to upload an image if none provided
    st.info("📌 Please upload an image to begin analysis.")