"""
Face Emotion Recognition Model
Detects emotion from facial images using CNN
"""

import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Emotion labels (matching audio model)
EMOTION_LABELS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

def build_face_model(input_shape=(48, 48, 1), num_classes=8):
    """Build lightweight CNN for face emotion recognition"""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def detect_face(image_path):
    """Detect face from image using OpenCV"""
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Load face cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) == 0:
        return None
    
    # Get largest face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face = gray[y:y+h, x:x+w]
    
    # Resize to 48x48
    face_resized = cv2.resize(face, (48, 48))
    
    return face_resized

def detect_face_webcam():
    """Capture face from webcam"""
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    print("Press SPACE to capture face, ESC to cancel")
    
    face_img = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        
        # Draw rectangles around faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        cv2.imshow('Face Capture - Press SPACE to capture', frame)
        
        key = cv2.waitKey(1)
        if key == 27:  # ESC
            break
        elif key == 32:  # SPACE
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                face_img = gray[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (48, 48))
                break
    
    cap.release()
    cv2.destroyAllWindows()
    
    return face_img

def predict_face_emotion(face_input, use_webcam=False):
    """
    Predict emotion from face
    
    Args:
        face_input: Image path or None (for webcam)
        use_webcam: If True, capture from webcam
    
    Returns:
        emotion: Predicted emotion label
        probabilities: Probability distribution
    """
    # Check if model exists
    model_path = '../models/face_emotion_model.h5' if os.path.exists('../models/face_emotion_model.h5') else 'models/face_emotion_model.h5'
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Face model not found! Please train the face model first.\n"
            "The face model requires FER2013 dataset or custom face training.\n"
            "For now, face emotion recognition is not available."
        )
    
    # Load model
    model = keras.models.load_model(model_path)
    
    # Get face image
    if use_webcam:
        face = detect_face_webcam()
    else:
        face = detect_face(face_input)
    
    if face is None:
        print("Error: No face detected!")
        return None, None
    
    # Preprocess
    face = face.astype('float32') / 255.0
    face = face.reshape(1, 48, 48, 1)
    
    # Predict
    predictions = model.predict(face, verbose=0)[0]
    predicted_class = np.argmax(predictions)
    predicted_emotion = EMOTION_LABELS[predicted_class]
    
    return predicted_emotion, predictions

def predict_face(image_path=None, use_webcam=False):
    """
    Main function to predict face emotion
    
    Args:
        image_path: Path to image file (if not using webcam)
        use_webcam: If True, capture from webcam
    """
    if not use_webcam and image_path is None:
        print("Error: Provide image_path or set use_webcam=True")
        return None, None
    
    if not use_webcam and not os.path.exists(image_path):
        print(f"Error: Image file not found: {image_path}")
        return None, None
    
    print("Analyzing face...")
    emotion, probs = predict_face_emotion(image_path, use_webcam)
    
    if emotion is None:
        return None, None
    
    # Display results
    print(f"\nPredicted Emotion: {emotion.upper()}")
    print(f"Confidence: {np.max(probs):.2%}")
    print("\nAll Probabilities:")
    for label, prob in zip(EMOTION_LABELS, probs):
        print(f"  {label:12s}: {prob:.2%}")
    
    return emotion, probs

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python face_model.py <image_path>")
        print("   or: python face_model.py webcam")
        sys.exit(1)
    
    if sys.argv[1].lower() == 'webcam':
        predict_face(use_webcam=True)
    else:
        predict_face(sys.argv[1])
