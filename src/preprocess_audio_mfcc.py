"""
MFCC Feature Extraction for Audio Emotion Recognition
RAVDESS Dataset - Optimized for Windows + Large Dataset
"""

import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from collections import Counter
import pickle

# ===============================
# CONFIGURATION
# ===============================

# 🔴 CHANGE THIS TO YOUR ACTUAL PATH
DATASET_PATH = r"G:\My Drive\EmotionAI_Project\dataset"

# If laptop is weak → set to 8
MAX_ACTORS = 8   # Use 24 for full dataset


# Emotion mapping (RAVDESS official)
EMOTIONS = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}


# ===============================
# FEATURE EXTRACTION
# ===============================

def extract_mfcc(file_path, n_mfcc=40, max_len=100):
    try:
        audio, sr = librosa.load(file_path, sr=22050)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)

        if mfcc.shape[1] < max_len:
            mfcc = np.pad(mfcc,
                          ((0, 0), (0, max_len - mfcc.shape[1])),
                          mode='constant')
        else:
            mfcc = mfcc[:, :max_len]

        return mfcc.flatten()

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None


# ===============================
# LOAD DATASET
# ===============================

def load_ravdess_data():
    features = []
    labels = []

    print("\nLoading RAVDESS dataset...")

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset path not found: {DATASET_PATH}")

    actor_folders = sorted([
        f for f in os.listdir(DATASET_PATH)
        if f.startswith("Actor_")
    ])

    if MAX_ACTORS:
        actor_folders = actor_folders[:MAX_ACTORS]

    print(f"Using {len(actor_folders)} actors")

    for actor in actor_folders:
        actor_path = os.path.join(DATASET_PATH, actor)

        for file in os.listdir(actor_path):
            if file.endswith(".wav"):

                parts = file.split("-")
                emotion_code = parts[2]

                if emotion_code not in EMOTIONS:
                    continue

                file_path = os.path.join(actor_path, file)

                mfcc = extract_mfcc(file_path)

                if mfcc is not None:
                    features.append(mfcc)
                    labels.append(emotion_code)

    print(f"Loaded {len(features)} samples")
    return np.array(features), np.array(labels)


# ===============================
# MAIN PIPELINE
# ===============================

def preprocess_and_save():

    X, y = load_ravdess_data()

    if len(X) == 0:
        print("No data loaded!")
        return

    print("\nClass distribution:")
    print(Counter(y))

    # Create stable mapping (VERY IMPORTANT)
    unique_emotions = sorted(list(set(y)))
    emotion_to_int = {code: idx for idx, code in enumerate(unique_emotions)}
    int_to_emotion = {idx: EMOTIONS[code] for code, idx in emotion_to_int.items()}

    y_encoded = np.array([emotion_to_int[label] for label in y])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    os.makedirs("models", exist_ok=True)

    data = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "emotion_to_int": emotion_to_int,
        "int_to_emotion": int_to_emotion
    }

    with open("models/audio_mfcc_data.pkl", "wb") as f:
        pickle.dump(data, f)

    print("\nPreprocessing Complete!")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Feature dimension:", X_train.shape[1])
    print("Saved to models/audio_mfcc_data.pkl")


if __name__ == "__main__":
    preprocess_and_save()