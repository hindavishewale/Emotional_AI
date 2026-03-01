"""
FER2013 Face Dataset Preprocessing - Image Folders Version
Loads images from train/test folders
"""

import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
import pickle

# Emotion folder names to our 8 classes
EMOTION_FOLDERS = {
    'angry': 'angry',
    'disgust': 'disgust',
    'fear': 'fearful',
    'happy': 'happy',
    'sad': 'sad',
    'surprise': 'surprised',
    'neutral': 'neutral'
}

EMOTION_LABELS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

def load_images_from_folder(base_path):
    """Load images from train/test folder structure"""
    images = []
    labels = []
    
    print(f"Loading images from: {base_path}")
    
    # Check for train and test folders
    for split in ['train', 'test']:
        split_path = os.path.join(base_path, split)
        
        if not os.path.exists(split_path):
            print(f"Warning: {split} folder not found, skipping...")
            continue
        
        # Load each emotion folder
        for emotion_folder in os.listdir(split_path):
            emotion_path = os.path.join(split_path, emotion_folder)
            
            if not os.path.isdir(emotion_path):
                continue
            
            # Map folder name to our emotion
            emotion_name = EMOTION_FOLDERS.get(emotion_folder.lower())
            if not emotion_name:
                print(f"Skipping unknown emotion: {emotion_folder}")
                continue
            
            emotion_idx = EMOTION_LABELS.index(emotion_name)
            
            # Load all images in this emotion folder
            for img_file in os.listdir(emotion_path):
                if img_file.endswith(('.jpg', '.png', '.jpeg')):
                    img_path = os.path.join(emotion_path, img_file)
                    
                    # Read image
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    
                    if img is not None:
                        # Resize to 48x48
                        img = cv2.resize(img, (48, 48))
                        img = img.reshape(48, 48, 1)
                        
                        images.append(img)
                        labels.append(emotion_idx)
            
            print(f"  Loaded {emotion_folder}: {len([l for l in labels if l == emotion_idx])} images")
    
    print(f"\nTotal images loaded: {len(images)}")
    return np.array(images), np.array(labels)

def preprocess_and_save():
    """Main preprocessing pipeline"""
    
    # 🔴 CHANGE THIS TO YOUR FER2013 BASE PATH
    base_path = r"G:\My Drive\EmotionAI_Project\fer2013"
    
    if not os.path.exists(base_path):
        print(f"Error: Path not found: {base_path}")
        print("Please update the base_path variable to your FER2013 folder location")
        return
    
    # Load images
    X, y = load_images_from_folder(base_path)
    
    if len(X) == 0:
        print("No images loaded! Check folder structure:")
        print("Expected: fer2013/train/angry/, fer2013/train/happy/, etc.")
        return
    
    # Normalize pixel values
    X = X.astype('float32') / 255.0
    
    # Split dataset (if not already split by folders)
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
