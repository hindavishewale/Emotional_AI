"""
Multimodal Emotion Recognition Demo
Integrates audio, face, and text emotion recognition with fusion
"""

import os
import sys
import numpy as np

# Import all model modules
from predict_audio import predict_audio
from face_model import predict_face
from text_model import predict_text_emotion
from fusion_model import fuse_predictions, display_fusion_results

# Emotion labels
EMOTION_LABELS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

class EmotionTimeline:
    """Track emotion predictions over time"""
    def __init__(self):
        self.timeline = []
    
    def add_prediction(self, timestamp, audio_emotion, face_emotion, text_emotion, final_emotion):
        """Add a prediction to timeline"""
        self.timeline.append({
            'timestamp': timestamp,
            'audio': audio_emotion,
            'face': face_emotion,
            'text': text_emotion,
            'final': final_emotion
        })
    
    def display(self):
        """Display emotion timeline"""
        if not self.timeline:
            return
        
        print("\n" + "="*60)
        print("EMOTION TIMELINE")
        print("="*60)
        for i, entry in enumerate(self.timeline, 1):
            print(f"\nPrediction #{i}:")
            print(f"  Audio: {entry['audio']}")
            print(f"  Face:  {entry['face']}")
            print(f"  Text:  {entry['text']}")
            print(f"  Final: {entry['final'].upper()}")
        print("="*60)

def run_multimodal_demo(audio_path=None, image_path=None, text_input=None, 
                       use_webcam=False, audio_model='mfcc', fusion_method='weighted'):
    """
    Run complete multimodal emotion recognition
    
    Args:
        audio_path: Path to audio file
        image_path: Path to image file (or None for webcam)
        text_input: Text string
        use_webcam: If True, capture face from webcam
        audio_model: 'mfcc' or 'cnn'
        fusion_method: 'weighted' or 'neural'
    """
    print("\n" + "="*60)
    print("MULTIMODAL EMOTION RECOGNITION SYSTEM")
    print("="*60)
    
    # Initialize results
    audio_emotion = None
    audio_probs = None
    face_emotion = None
    face_probs = None
    text_emotion = None
    text_probs = None
    
    # 1. Audio Prediction
    if audio_path:
        print("\n[1/3] Processing Audio...")
        print("-" * 60)
        audio_emotion, audio_probs = predict_audio(audio_path, audio_model)
        if audio_emotion is None:
            print("Warning: Audio prediction failed. Using neutral default.")
            audio_emotion = 'neutral'
            audio_probs = np.zeros(8)
            audio_probs[0] = 1.0
    else:
        print("\n[1/3] No audio provided. Skipping audio analysis.")
        audio_emotion = 'neutral'
        audio_probs = np.zeros(8)
        audio_probs[0] = 1.0
    
    # 2. Face Prediction
    print("\n[2/3] Processing Face...")
    print("-" * 60)
    if use_webcam or image_path:
        face_emotion, face_probs = predict_face(image_path, use_webcam)
        if face_emotion is None:
            print("Warning: Face prediction failed. Using neutral default.")
            face_emotion = 'neutral'
            face_probs = np.zeros(8)
            face_probs[0] = 1.0
    else:
        print("No face input provided. Skipping face analysis.")
        face_emotion = 'neutral'
        face_probs = np.zeros(8)
        face_probs[0] = 1.0
    
    # 3. Text Prediction
    print("\n[3/3] Processing Text...")
    print("-" * 60)
    if text_input and len(text_input.strip()) > 0:
        text_emotion, text_probs = predict_text_emotion(text_input)
        if text_emotion is None:
            print("Warning: Text prediction failed. Using neutral default.")
            text_emotion = 'neutral'
            text_probs = np.zeros(8)
            text_probs[0] = 1.0
    else:
        print("No text input provided. Skipping text analysis.")
        text_emotion = 'neutral'
        text_probs = np.zeros(8)
        text_probs[0] = 1.0
    
    # 4. Fusion
    print("\n[4/4] Fusing Predictions...")
    print("-" * 60)
    print(f"Fusion method: {fusion_method.upper()}")
    
    final_emotion, final_probs = fuse_predictions(
        audio_probs, face_probs, text_probs,
        method=fusion_method
    )
    
    # Display results
    display_fusion_results(
        audio_emotion, audio_probs,
        face_emotion, face_probs,
        text_emotion, text_probs,
        final_emotion, final_probs
    )
    
    return {
        'audio': (audio_emotion, audio_probs),
        'face': (face_emotion, face_probs),
        'text': (text_emotion, text_probs),
        'final': (final_emotion, final_probs)
    }

def interactive_demo():
    """Interactive demo with user input"""
    print("\n" + "="*60)
    print("INTERACTIVE MULTIMODAL EMOTION RECOGNITION")
    print("="*60)
    
    timeline = EmotionTimeline()
    
    while True:
        print("\n--- New Prediction ---")
        
        # Get audio input
        audio_path = input("\nEnter audio file path (or press Enter to skip): ").strip()
        if audio_path and not os.path.exists(audio_path):
            print(f"Warning: File not found: {audio_path}")
            audio_path = None
        
        # Get face input
        face_choice = input("Face input - Enter 'webcam', image path, or press Enter to skip: ").strip()
        use_webcam = False
        image_path = None
        
        if face_choice.lower() == 'webcam':
            use_webcam = True
        elif face_choice and os.path.exists(face_choice):
            image_path = face_choice
        elif face_choice:
            print(f"Warning: File not found: {face_choice}")
        
        # Get text input
        text_input = input("Enter text (or press Enter to skip): ").strip()
        
        # Get fusion method
        fusion_method = input("Fusion method (weighted/neural) [default: weighted]: ").strip().lower()
        if fusion_method not in ['weighted', 'neural']:
            fusion_method = 'weighted'
        
        # Run prediction
        results = run_multimodal_demo(
            audio_path=audio_path,
            image_path=image_path,
            text_input=text_input,
            use_webcam=use_webcam,
            fusion_method=fusion_method
        )
        
        # Add to timeline
        import time
        timeline.add_prediction(
            timestamp=time.time(),
            audio_emotion=results['audio'][0],
            face_emotion=results['face'][0],
            text_emotion=results['text'][0],
            final_emotion=results['final'][0]
        )
        
        # Continue?
        continue_choice = input("\nRun another prediction? (y/n): ").strip().lower()
        if continue_choice != 'y':
            break
    
    # Display timeline
    timeline.display()
    print("\nThank you for using the Multimodal Emotion Recognition System!")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == 'interactive':
        # Interactive mode
        interactive_demo()
    elif len(sys.argv) >= 4:
        # Command line mode
        audio_path = sys.argv[1] if sys.argv[1] != 'none' else None
        image_path = sys.argv[2] if sys.argv[2] not in ['none', 'webcam'] else None
        use_webcam = sys.argv[2] == 'webcam'
        text_input = sys.argv[3] if sys.argv[3] != 'none' else None
        
        run_multimodal_demo(
            audio_path=audio_path,
            image_path=image_path,
            text_input=text_input,
            use_webcam=use_webcam
        )
    else:
        print("Usage:")
        print("  Interactive mode:")
        print("    python run_multimodal_demo.py interactive")
        print("\n  Command line mode:")
        print("    python run_multimodal_demo.py <audio_path> <image_path|webcam|none> <text>")
        print("\nExamples:")
        print("  python run_multimodal_demo.py interactive")
        print('  python run_multimodal_demo.py audio.wav image.jpg "I am happy"')
        print('  python run_multimodal_demo.py audio.wav webcam "Hello world"')
        print('  python run_multimodal_demo.py none none "Just text input"')
