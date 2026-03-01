"""
Audio Emotion Prediction
Predicts emotion from audio file using trained models
"""

import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow import keras
import pickle

# Emotion mapping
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

def extract_mfcc(file_path, n_mfcc=40, max_len=100):
    """Extract MFCC features from audio file"""
    audio, sr = librosa.load(file_path, sr=22050, duration=3)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    
    if mfcc.shape[1] < max_len:
        mfcc = np.pad(mfcc, ((0, 0), (0, max_len - mfcc.shape[1])), mode='constant')
    else:
        mfcc = mfcc[:, :max_len]
    
    return mfcc.T.flatten()

def extract_mel_spectrogram(file_path, n_mels=128, max_len=130):
    """Extract mel spectrogram from audio file"""
    audio, sr = librosa.load(file_path, sr=22050, duration=3)
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    if mel_spec_db.shape[1] < max_len:
        mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, max_len - mel_spec_db.shape[1])), mode='constant')
    else:
        mel_spec_db = mel_spec_db[:, :max_len]
    
    return mel_spec_db

def predict_emotion_mfcc(audio_path):
    """Predict emotion using MFCC model"""
    model_path = '../models/audio_mfcc_model.h5' if os.path.exists('../models/audio_mfcc_model.h5') else 'models/audio_mfcc_model.h5'
    if not os.path.exists(model_path):
        print("Error: MFCC model not found!")
        return None, None
    
    # Load model
    model = keras.models.load_model(model_path)
    
    # Extract features
    features = extract_mfcc(audio_path)
    features = features.reshape(1, -1)
    
    # Predict
    predictions = model.predict(features, verbose=0)[0]
    predicted_class = np.argmax(predictions)
    
    # Get emotion label
    emotion_labels = [EMOTIONS[f'{i+1:02d}'] for i in range(len(EMOTIONS))]
    predicted_emotion = emotion_labels[predicted_class]
    
    return predicted_emotion, predictions

def predict_emotion_cnn(audio_path):
    """Predict emotion using CNN model"""
    model_path = '../models/audio_cnn_model.h5' if os.path.exists('../models/audio_cnn_model.h5') else 'models/audio_cnn_model.h5'
    if not os.path.exists(model_path):
        print("Error: CNN model not found!")
        return None, None
    
    # Load model
    model = keras.models.load_model(model_path)
    
    # Extract features
    features = extract_mel_spectrogram(audio_path)
    features = features.reshape(1, features.shape[0], features.shape[1], 1)
    
    # Predict
    predictions = model.predict(features, verbose=0)[0]
    predicted_class = np.argmax(predictions)
    
    # Get emotion label
    emotion_labels = [EMOTIONS[f'{i+1:02d}'] for i in range(len(EMOTIONS))]
    predicted_emotion = emotion_labels[predicted_class]
    
    return predicted_emotion, predictions

def predict_audio(audio_path, model_type='mfcc'):
    """
    Predict emotion from audio file
    
    Args:
        audio_path: Path to audio file
        model_type: 'mfcc' or 'cnn'
    
    Returns:
        emotion: Predicted emotion label
        probabilities: Probability distribution over all emotions
    """
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found: {audio_path}")
        return None, None
    
    print(f"Analyzing audio: {audio_path}")
    print(f"Using model: {model_type.upper()}")
    
    if model_type == 'mfcc':
        emotion, probs = predict_emotion_mfcc(audio_path)
    elif model_type == 'cnn':
        emotion, probs = predict_emotion_cnn(audio_path)
    else:
        print(f"Error: Unknown model type: {model_type}")
        return None, None
    
    if emotion is None:
        return None, None
    
    # Display results
    emotion_labels = [EMOTIONS[f'{i+1:02d}'] for i in range(len(EMOTIONS))]
    
    print(f"\nPredicted Emotion: {emotion.upper()}")
    print(f"Confidence: {np.max(probs):.2%}")
    print("\nAll Probabilities:")
    for label, prob in zip(emotion_labels, probs):
        print(f"  {label:12s}: {prob:.2%}")
    
    return emotion, probs

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python predict_audio.py <audio_file_path> [model_type]")
        print("model_type: 'mfcc' (default) or 'cnn'")
        sys.exit(1)
    
    audio_path = sys.argv[1]
    model_type = sys.argv[2] if len(sys.argv) > 2 else 'mfcc'
    
    predict_audio(audio_path, model_type)
