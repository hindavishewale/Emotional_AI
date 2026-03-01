"""
Streamlit Web Application for Multimodal Emotion Recognition
Real-time interactive UI for emotion detection
"""

import streamlit as st
import numpy as np
import os
import sys
from PIL import Image

# Import existing backend modules
from predict_audio import predict_audio
from face_model import predict_face_emotion
from text_model import predict_text_emotion
from fusion_model import fuse_predictions
from ui_utils import (create_probability_chart, display_emotion_badge, 
                      display_timeline, create_custom_css, EMOTION_LABELS)

# Page configuration
st.set_page_config(
    page_title="Emotion Recognition System",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply custom CSS
create_custom_css()

# Initialize session state
if 'timeline' not in st.session_state:
    st.session_state.timeline = []
if 'audio_result' not in st.session_state:
    st.session_state.audio_result = None
if 'face_result' not in st.session_state:
    st.session_state.face_result = None
if 'text_result' not in st.session_state:
    st.session_state.text_result = None

# Header
st.markdown("""
<div class="main-header">
    <h1>🎭 Multimodal Real-Time Emotion Recognition System</h1>
    <p>Detect emotions using Audio, Face, and Text with AI-powered fusion</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("⚙️ Settings")
st.sidebar.markdown("---")

fusion_method = st.sidebar.selectbox(
    "Fusion Method",
    ["weighted", "neural"],
    help="Method to combine multimodal predictions"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Session Stats")
st.sidebar.metric("Predictions Made", len(st.session_state.timeline))

if st.sidebar.button("🗑️ Clear Session"):
    st.session_state.timeline = []
    st.session_state.audio_result = None
    st.session_state.face_result = None
    st.session_state.text_result = None
    st.rerun()

# Main content - 3 columns
col1, col2, col3 = st.columns(3)

# ============================================================================
# AUDIO SECTION
# ============================================================================
with col1:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("🎵 Audio Emotion")
    
    audio_option = st.radio("Audio Input:", ["Upload File", "Record Microphone"], key="audio_radio")
    
    if audio_option == "Upload File":
        audio_file = st.file_uploader("Upload audio file", type=['wav', 'mp3'], key="audio_upload")
        
        if audio_file and st.button("🎯 Analyze Audio", key="analyze_audio_upload"):
            with st.spinner("Analyzing audio..."):
                # Save uploaded file
                temp_path = f"temp_audio_{audio_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(audio_file.read())
                
                # Predict
                emotion, probs = predict_audio(temp_path, 'mfcc')
                
                if emotion:
                    st.session_state.audio_result = (emotion, probs)
                    st.success(f"Detected: **{emotion.upper()}**")
                    st.pyplot(create_probability_chart(probs, "Audio Probabilities"))
                
                # Cleanup
                if os.path.exists(temp_path):
                    os.remove(temp_path)
    
    else:  # Record Microphone
        duration = st.slider("Recording Duration (seconds)", 2, 5, 3, key="audio_duration")
        
        if st.button("🎙️ Start Recording", key="record_audio"):
            with st.spinner(f"Recording for {duration} seconds..."):
                try:
                    from realtime_audio import record_audio
                    audio_path = record_audio(duration=duration)
                    
                    # Predict
                    emotion, probs = predict_audio(audio_path, 'mfcc')
                    
                    if emotion:
                        st.session_state.audio_result = (emotion, probs)
                        st.success(f"Detected: **{emotion.upper()}**")
                        st.pyplot(create_probability_chart(probs, "Audio Probabilities"))
                except Exception as e:
                    st.error(f"Recording error: {e}")
    
    st.markdown('</div>', unsafe_allow_html=True)

# ============================================================================
# FACE SECTION
# ============================================================================
with col2:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("😊 Face Emotion")
    
    face_option = st.radio("Face Input:", ["Upload Image", "Capture Webcam"], key="face_radio")
    
    if face_option == "Upload Image":
        face_file = st.file_uploader("Upload face image", type=['jpg', 'jpeg', 'png'], key="face_upload")
        
        if face_file and st.button("🎯 Analyze Face", key="analyze_face_upload"):
            with st.spinner("Analyzing face..."):
                temp_path = f"temp_face_{face_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(face_file.read())
                
                st.image(temp_path, caption="Uploaded Image", width=300)
                
                try:
                    emotion, probs = predict_face_emotion(temp_path, use_webcam=False)
                    
                    if emotion:
                        st.session_state.face_result = (emotion, probs)
                        st.success(f"Detected: **{emotion.upper()}**")
                        st.pyplot(create_probability_chart(probs, "Face Probabilities"))
                except Exception as e:
                    st.error(f"Error: {e}")
                
                if os.path.exists(temp_path):
                    os.remove(temp_path)
    
    else:
        st.info("Click button to open webcam. Press SPACE to capture, ESC to cancel.")
        
        if st.button("📷 Open Webcam", key="capture_webcam"):
            with st.spinner("Opening webcam..."):
                try:
                    from realtime_face import capture_face
                    face_path = capture_face()
                    
                    if face_path:
                        st.image(face_path, caption="Captured Face", width=300)
                        
                        emotion, probs = predict_face_emotion(face_path, use_webcam=False)
                        
                        if emotion:
                            st.session_state.face_result = (emotion, probs)
                            st.success(f"Detected: **{emotion.upper()}**")
                            st.pyplot(create_probability_chart(probs, "Face Probabilities"))
                except Exception as e:
                    st.error(f"Error: {e}")
    
    st.markdown('</div>', unsafe_allow_html=True)

# ============================================================================
# TEXT SECTION
# ============================================================================
with col3:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("📝 Text Emotion")
    
    text_input = st.text_area("Enter text:", height=100, key="text_input", 
                               placeholder="Type your message here...")
    
    if st.button("🎯 Analyze Text", key="analyze_text"):
        if text_input.strip():
            with st.spinner("Analyzing text..."):
                emotion, probs = predict_text_emotion(text_input)
                
                if emotion:
                    st.session_state.text_result = (emotion, probs)
                    st.success(f"Detected: **{emotion.upper()}**")
                    st.pyplot(create_probability_chart(probs, "Text Probabilities"))
        else:
            st.warning("Please enter some text")
    
    st.markdown('</div>', unsafe_allow_html=True)

# ============================================================================
# FUSION SECTION
# ============================================================================
st.markdown("---")
st.markdown("## 🔀 Multimodal Fusion")

if st.button("🚀 Fuse All Modalities", key="fuse_button", type="primary"):
    audio_res = st.session_state.audio_result
    face_res = st.session_state.face_result
    text_res = st.session_state.text_result
    
    # Check if at least one modality has results
    if audio_res or face_res or text_res:
        with st.spinner("Fusing predictions..."):
            # Prepare probabilities (use neutral default if missing)
            audio_probs = audio_res[1] if audio_res else np.array([1.0] + [0.0]*7)
            face_probs = face_res[1] if face_res else np.array([1.0] + [0.0]*7)
            text_probs = text_res[1] if text_res else np.array([1.0] + [0.0]*7)
            
            # Fuse
            final_emotion, final_probs = fuse_predictions(
                audio_probs, face_probs, text_probs,
                method=fusion_method
            )
            
            # Display results
            st.markdown("### 🎯 Final Prediction")
            display_emotion_badge(final_emotion, np.max(final_probs))
            
            col_a, col_b = st.columns(2)
            
            with col_a:
                st.markdown("#### Individual Results")
                if audio_res:
                    st.write(f"🎵 Audio: **{audio_res[0].upper()}** ({np.max(audio_res[1]):.1%})")
                if face_res:
                    st.write(f"😊 Face: **{face_res[0].upper()}** ({np.max(face_res[1]):.1%})")
                if text_res:
                    st.write(f"📝 Text: **{text_res[0].upper()}** ({np.max(text_res[1]):.1%})")
            
            with col_b:
                st.pyplot(create_probability_chart(final_probs, "Fused Probabilities"))
            
            # Add to timeline
            st.session_state.timeline.append({
                'emotion': final_emotion,
                'confidence': np.max(final_probs)
            })
    else:
        st.warning("⚠️ Please analyze at least one modality before fusion")

# ============================================================================
# TIMELINE
# ============================================================================
if st.session_state.timeline:
    st.markdown("---")
    st.markdown("## 📈 Emotion Timeline")
    display_timeline(st.session_state.timeline)

# Footer
st.markdown("""
<div class="footer">
    <p>🎓 <strong>Final Year Deep Learning Project</strong></p>
    <p>Multimodal Emotion Recognition System | Audio + Face + Text Fusion</p>
</div>
""", unsafe_allow_html=True)
