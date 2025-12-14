# app.py

import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os

# ----------------------------
# Load the Deepfake model
# ----------------------------
MODEL_PATH = "deepfake_model.h5"

@st.cache_resource
def load_deepfake_model():
    model = load_model(MODEL_PATH, compile=False)
    return model

model = load_deepfake_model()
st.write("✅ Model loaded successfully!")

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("Deepfake Detection System")
st.write("Upload a video to detect deepfake content.")
st.caption("This system analyzes video frames using a CNN-based deepfake detection model.")


uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "mov", "avi"])

if uploaded_file is not None:
    # Save uploaded video temporarily
    temp_video_path = "temp_video.mp4"
    with open(temp_video_path, "wb") as f:
        f.write(uploaded_file.read())

    st.video(temp_video_path)  # Display the uploaded video

    # ----------------------------
    # Extract frames from video
    # ----------------------------
    cap = cv2.VideoCapture(temp_video_path)
    frames = []
    frame_count = 0
    st.info("Processing video frames...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Convert BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Resize to model input
        frame_resized = cv2.resize(frame, (224, 224))
        # Normalize
        frame_normalized = frame_resized / 255.0
        frames.append(frame_normalized)
        frame_count += 1

    cap.release()
    st.success(f"Extracted {frame_count} frames.")

    # ----------------------------
    # Form clips for prediction
    # ----------------------------
    clip_length = 16  # frames per clip
    clips = []
    for i in range(0, len(frames) - clip_length + 1, clip_length):
        clip = np.array(frames[i:i + clip_length])  # (16, 224, 224, 3)
        clips.append(clip)

    clips = np.array(clips)  # (num_clips, 16, 224, 224, 3)

    # ----------------------------
    # Predict on clips
    # ----------------------------
    st.info("Predicting deepfake probability...")
    st.info("Predicting deepfake probability...")

    preds = []

    for frame in frames:
        frame = np.expand_dims(frame, axis=0)  # (1, 224, 224, 3)
        pred = model.predict(frame, verbose=0)
        preds.append(pred[0][0])

    fake_prob = float(np.mean(preds))

    st.write(f"**Probability of Deepfake:** {fake_prob:.2f}")

    # ----------------------------
    # Show result
    # ----------------------------
    if fake_prob > 0.5:
        st.error("This video is likely FAKE ❌")
    else:
        st.success("This video is likely REAL ✅")

    # Optional: show first 5 frames
    st.write("Sample frames:")
    for i, frame in enumerate(frames[:5]):
        st.image(frame, caption=f"Frame {i+1}", use_column_width=True)
