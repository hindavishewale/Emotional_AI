"""
Mel Spectrogram Generation for Audio Emotion Recognition
Generates mel spectrograms from RAVDESS dataset for CNN training
"""

import os
import numpy as np
import librosa
import librosa.display
from sklearn.model_selection import train_test_split
import pickle

# Emotion mapping for RAVDESS dataset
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

def extract_mel_spectrogram(file_path, n_mels=128, max_len=130):
    """Extract mel spectrogram from audio file"""
    try:
        audio, sr = librosa.load(file_path, sr=22050, duration=3)
        mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Pad or truncate to fixed length
        if mel_spec_db.shape[1] < max_len:
            mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, max_len - mel_spec_db.shape[1])), mode='constant')
        else:
            mel_spec_db = mel_spec_db[:, :max_len]
        
        return mel_spec_db
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def load_ravdess_data(dataset_path):
    """Load RAVDESS dataset and extract mel spectrograms"""
    features = []
    labels = []
    
    print("Loading RAVDESS dataset and generating spectrograms...")
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")
    
    actor_folders = [f for f in os.listdir(dataset_path) 
                     if f.startswith('Actor_') and os.path.isdir(os.path.join(dataset_path, f))]
    
    if len(actor_folders) == 0:
        raise FileNotFoundError(f"No Actor folders found in {dataset_path}. Please download RAVDESS dataset.")
    
    print(f"Found {len(actor_folders)} Actor folders")
    
    for actor_folder in actor_folders:
        actor_path = os.path.join(dataset_path, actor_folder)
        
        if not os.path.isdir(actor_path):
            continue
            
        for file_name in os.listdir(actor_path):
            if not file_name.endswith('.wav'):
                continue
                
            parts = file_name.split('-')
            emotion_code = parts[2]
            
            if emotion_code not in EMOTIONS:
                continue
            
            file_path = os.path.join(actor_path, file_name)
            mel_spec = extract_mel_spectrogram(file_path)
            
            if mel_spec is not None:
                features.append(mel_spec)
                labels.append(emotion_code)
                
    print(f"Loaded {len(features)} audio samples")
    return np.array(features), np.array(labels)

def preprocess_and_save():
    """Main preprocessing pipeline"""
    dataset_path = '../dataset' if os.path.exists('../dataset') else 'dataset'
    
    if not os.path.exists(dataset_path):
        print(f"ERROR: {dataset_path} folder not found!")
        print("Please download RAVDESS dataset from: https://zenodo.org/record/1188976")
        print("Extract Actor folders to dataset/ directory")
        return
    
    # Extract features
    X, y = load_ravdess_data(dataset_path)
    
    if len(X) == 0:
        print("ERROR: No data loaded! Check dataset structure.")
        print("Expected structure: dataset/Actor_XX/*.wav")
        return
    
    print(f"\n✓ Successfully loaded {len(X)} audio samples")
    print(f"✓ Spectrogram shape: {X.shape}")
    print(f"✓ Number of classes: {len(EMOTIONS)}")
    
    # Reshape for CNN: (samples, height, width, channels)
    X = X.reshape(X.shape[0], X.shape[1], X.shape[2], 1)
    
    # Convert emotion codes to integers
    emotion_to_int = {code: idx for idx, code in enumerate(sorted(EMOTIONS.keys()))}
    y_encoded = np.array([emotion_to_int[label] for label in y])
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Save preprocessed data
    os.makedirs('models', exist_ok=True)
    
    data = {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'emotion_map': EMOTIONS,
        'emotion_to_int': emotion_to_int
    }
    
    with open('models/audio_spectrogram_data.pkl', 'wb') as f:
        pickle.dump(data, f)
    
    print(f"\nPreprocessing complete!")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Spectrogram shape: {X_train.shape[1:]}")
    print(f"Saved to: models/audio_spectrogram_data.pkl")

if __name__ == "__main__":
    preprocess_and_save()
