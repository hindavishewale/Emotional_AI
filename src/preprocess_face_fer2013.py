"""
FER2013 Face Dataset Preprocessing
Prepares face images for emotion recognition training
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import pickle

# FER2013 emotion mapping to our 8 classes
FER_TO_EMOTION = {
    0: 'angry',      # angry
    1: 'disgust',    # disgust
    2: 'fearful',    # fear
    3: 'happy',      # happy
    4: 'sad',        # sad
    5: 'surprised',  # surprise
    6: 'neutral',    # neutral
}

# Our 8 emotion classes
EMOTION_LABELS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

def load_fer2013_csv(csv_path):
    """Load FER2013 from CSV file"""
    print("Loading FER2013 dataset...")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"FER2013 CSV not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    
    images = []
    labels = []
    
    for idx, row in df.iterrows():
        # Parse pixel string
        pixels = np.array([int(p) for p in row['pixels'].split()], dtype=np.uint8)
        image = pixels.reshape(48, 48, 1)
        
        # Map FER emotion to our labels
        fer_emotion = row['emotion']
        if fer_emotion in FER_TO_EMOTION:
            emotion_name = FER_TO_EMOTION[fer_emotion]
            emotion_idx = EMOTION_LABELS.index(emotion_name)
            
            images.append(image)
            labels.append(emotion_idx)
        
        if (idx + 1) % 5000 == 0:
            print(f"Processed {idx + 1} images...")
    
    print(f"Loaded {len(images)} face images")
    return np.array(images), np.array(labels)

def preprocess_and_save():
    """Main preprocessing pipeline"""
    
    # Path to FER2013 CSV - 🔴 CHANGE THIS TO YOUR ACTUAL PATH
   csv_path = r"C:\Users\hinda\Downloads\fer2013.csv"# Update this path!
    
    # Load data
    X, y = load_fer2013_csv(csv_path)
    
    if len(X) == 0:
        print("No data loaded!")
        return
    
    # Normalize pixel values
    X = X.astype('float32') / 255.0
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Save preprocessed data
    os.makedirs("models", exist_ok=True)
    
    data = {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'emotion_labels': EMOTION_LABELS
    }
    
    print("\nSaving preprocessed data...")
    with open('models/face_data.pkl', 'wb') as f:
        pickle.dump(data, f)
    
    print("\nPreprocessing Complete!")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Image shape: {X_train.shape[1:]}")
    print(f"Saved to: models/face_data.pkl")

if __name__ == "__main__":
    preprocess_and_save()
