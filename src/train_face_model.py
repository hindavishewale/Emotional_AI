"""
Train Face Emotion Recognition Model
Note: This requires FER2013 dataset or custom face images
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import cv2

EMOTION_LABELS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

def build_face_model(input_shape=(48, 48, 1), num_classes=8):
    """Build CNN for face emotion recognition"""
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

def train_face_model():
    """Train face emotion model"""
    print("="*60)
    print("FACE EMOTION MODEL TRAINING")
    print("="*60)
    
    print("\n⚠️  IMPORTANT: Face model training requires FER2013 dataset")
    print("   or custom labeled face images.")
    print("\nFER2013 dataset download:")
    print("   https://www.kaggle.com/datasets/msambare/fer2013")
    print("\nThis script is a template. You need to:")
    print("   1. Download FER2013 dataset")
    print("   2. Preprocess images to 48x48 grayscale")
    print("   3. Map FER2013 labels to 8 emotion classes")
    print("   4. Train the model")
    print("\nFor now, face emotion recognition will not be available")
    print("in the web app until this model is trained.")
    print("\nThe audio and text models will work independently.")
    
    # Create placeholder model for demonstration
    print("\n" + "="*60)
    choice = input("Create untrained placeholder model? (y/n): ").strip().lower()
    
    if choice == 'y':
        model = build_face_model()
        os.makedirs('../models', exist_ok=True)
        model.save('../models/face_emotion_model.h5')
        print("\n✓ Placeholder model created (NOT TRAINED)")
        print("  This model will give random predictions.")
        print("  Train with real data for accurate results.")
    else:
        print("\nSkipped. Face model not created.")

if __name__ == "__main__":
    train_face_model()
