"""
UI Utilities for Streamlit App
Helper functions for visualization and display
"""

import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

EMOTION_LABELS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

EMOTION_COLORS = {
    'neutral': '#95a5a6',
    'calm': '#3498db',
    'happy': '#f39c12',
    'sad': '#34495e',
    'angry': '#e74c3c',
    'fearful': '#9b59b6',
    'disgust': '#16a085',
    'surprised': '#e67e22'
}

EMOTION_EMOJIS = {
    'neutral': '😐',
    'calm': '😌',
    'happy': '😊',
    'sad': '😢',
    'angry': '😠',
    'fearful': '😨',
    'disgust': '🤢',
    'surprised': '😲'
}

def create_probability_chart(probabilities, title="Emotion Probabilities"):
    """Create horizontal bar chart for emotion probabilities"""
    fig, ax = plt.subplots(figsize=(8, 4))
    
    colors = [EMOTION_COLORS[label] for label in EMOTION_LABELS]
    y_pos = np.arange(len(EMOTION_LABELS))
    
    ax.barh(y_pos, probabilities, color=colors, alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(EMOTION_LABELS)
    ax.set_xlabel('Probability')
    ax.set_title(title)
    ax.set_xlim(0, 1)
    
    for i, v in enumerate(probabilities):
        ax.text(v + 0.01, i, f'{v:.2%}', va='center')
    
    plt.tight_layout()
    return fig

def display_emotion_badge(emotion, confidence):
    """Display emotion as colored badge"""
    emoji = EMOTION_EMOJIS.get(emotion, '❓')
    color = EMOTION_COLORS.get(emotion, '#95a5a6')
    
    st.markdown(f"""
    <div style="background-color: {color}; padding: 20px; border-radius: 10px; text-align: center;">
        <h1 style="color: white; margin: 0;">{emoji} {emotion.upper()}</h1>
        <h3 style="color: white; margin: 10px 0 0 0;">Confidence: {confidence:.1%}</h3>
    </div>
    """, unsafe_allow_html=True)

def display_timeline(timeline_data):
    """Display emotion timeline"""
    if not timeline_data:
        return
    
    fig, ax = plt.subplots(figsize=(10, 3))
    
    emotions = [item['emotion'] for item in timeline_data]
    confidences = [item['confidence'] for item in timeline_data]
    indices = list(range(len(emotions)))
    
    colors = [EMOTION_COLORS[e] for e in emotions]
    
    ax.bar(indices, confidences, color=colors, alpha=0.8)
    ax.set_xticks(indices)
    ax.set_xticklabels([f"#{i+1}" for i in indices])
    ax.set_ylabel('Confidence')
    ax.set_title('Emotion Timeline')
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    st.pyplot(fig)

def create_custom_css():
    """Apply custom CSS styling"""
    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        color: #2c3e50;
        padding: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 30px;
    }
    .section-card {
        background-color: #f8f9fa;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .footer {
        text-align: center;
        padding: 20px;
        color: #7f8c8d;
        margin-top: 50px;
    }
    </style>
    """, unsafe_allow_html=True)
