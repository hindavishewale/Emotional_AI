"""
Configuration File for EmotionAI Project
Centralized settings for all models and parameters
"""

# ============================================================================
# EMOTION LABELS
# ============================================================================
EMOTION_LABELS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

EMOTION_MAP = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

# ============================================================================
# AUDIO MODEL SETTINGS
# ============================================================================

# MFCC Settings
MFCC_CONFIG = {
    'n_mfcc': 40,           # Number of MFCC coefficients
    'max_len': 100,         # Maximum time steps
    'sample_rate': 22050,   # Audio sample rate
    'duration': 3           # Audio duration in seconds
}

# Spectrogram Settings
SPECTROGRAM_CONFIG = {
    'n_mels': 128,          # Number of mel bands
    'max_len': 130,         # Maximum time steps
    'sample_rate': 22050,   # Audio sample rate
    'duration': 3           # Audio duration in seconds
}

# Audio Training Settings
AUDIO_TRAINING = {
    'test_size': 0.2,       # Train/test split ratio
    'batch_size': 32,       # Batch size for training
    'epochs': 100,          # Maximum epochs
    'early_stop_patience': 10,  # Early stopping patience
    'learning_rate': 0.001, # Initial learning rate
    'random_state': 42      # Random seed for reproducibility
}

# ============================================================================
# FACE MODEL SETTINGS
# ============================================================================

FACE_CONFIG = {
    'image_size': (48, 48), # Face image dimensions
    'grayscale': True,      # Use grayscale images
    'face_cascade': 'haarcascade_frontalface_default.xml',
    'scale_factor': 1.1,    # Face detection scale factor
    'min_neighbors': 5,     # Face detection min neighbors
    'min_size': (30, 30)    # Minimum face size
}

# Face Training Settings
FACE_TRAINING = {
    'batch_size': 32,
    'epochs': 100,
    'early_stop_patience': 15,
    'learning_rate': 0.001,
    'dropout_rate': 0.5
}

# ============================================================================
# TEXT MODEL SETTINGS
# ============================================================================

TEXT_CONFIG = {
    'model_name': 'j-hartmann/emotion-english-distilroberta-base',
    'device': -1,           # -1 for CPU, 0 for GPU
    'max_length': 512       # Maximum text length
}

# ============================================================================
# FUSION SETTINGS
# ============================================================================

FUSION_CONFIG = {
    'default_method': 'weighted',  # 'weighted' or 'neural'
    'weights': {
        'audio': 0.4,       # Weight for audio modality
        'face': 0.3,        # Weight for face modality
        'text': 0.3         # Weight for text modality
    }
}

# Neural Fusion Settings
FUSION_TRAINING = {
    'hidden_units': [64, 32],
    'dropout_rate': 0.3,
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 0.001
}

# ============================================================================
# FILE PATHS
# ============================================================================

PATHS = {
    'dataset': 'dataset',
    'models': 'models',
    'audio_mfcc_data': 'models/audio_mfcc_data.pkl',
    'audio_mfcc_model': 'models/audio_mfcc_model.h5',
    'audio_spectrogram_data': 'models/audio_spectrogram_data.pkl',
    'audio_cnn_model': 'models/audio_cnn_model.h5',
    'face_model': 'models/face_model.h5',
    'fusion_model': 'models/fusion_model.h5'
}

# ============================================================================
# VISUALIZATION SETTINGS
# ============================================================================

VIZ_CONFIG = {
    'figure_size': (12, 4),
    'dpi': 100,
    'style': 'default',
    'color_map': 'viridis'
}

# ============================================================================
# SYSTEM SETTINGS
# ============================================================================

SYSTEM_CONFIG = {
    'verbose': True,        # Print detailed logs
    'save_plots': True,     # Save training plots
    'use_gpu': False,       # Use GPU if available (set to False for CPU-only)
    'num_threads': 4        # Number of CPU threads
}

# ============================================================================
# DEMO SETTINGS
# ============================================================================

DEMO_CONFIG = {
    'show_probabilities': True,     # Show probability distributions
    'show_timeline': True,          # Show emotion timeline
    'confidence_threshold': 0.5,    # Minimum confidence for prediction
    'webcam_resolution': (640, 480) # Webcam resolution
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_emotion_label(emotion_code):
    """Convert emotion code to label"""
    return EMOTION_MAP.get(emotion_code, 'unknown')

def get_emotion_index(emotion_label):
    """Get index of emotion label"""
    try:
        return EMOTION_LABELS.index(emotion_label)
    except ValueError:
        return -1

def print_config():
    """Print current configuration"""
    print("="*60)
    print("EMOTIONAI PROJECT CONFIGURATION")
    print("="*60)
    
    print("\nEmotion Labels:")
    for i, label in enumerate(EMOTION_LABELS):
        print(f"  {i}: {label}")
    
    print("\nAudio Settings:")
    print(f"  MFCC coefficients: {MFCC_CONFIG['n_mfcc']}")
    print(f"  Sample rate: {MFCC_CONFIG['sample_rate']} Hz")
    print(f"  Duration: {MFCC_CONFIG['duration']} seconds")
    
    print("\nFace Settings:")
    print(f"  Image size: {FACE_CONFIG['image_size']}")
    print(f"  Grayscale: {FACE_CONFIG['grayscale']}")
    
    print("\nFusion Settings:")
    print(f"  Method: {FUSION_CONFIG['default_method']}")
    print(f"  Weights: Audio={FUSION_CONFIG['weights']['audio']}, "
          f"Face={FUSION_CONFIG['weights']['face']}, "
          f"Text={FUSION_CONFIG['weights']['text']}")
    
    print("\nSystem Settings:")
    print(f"  GPU: {SYSTEM_CONFIG['use_gpu']}")
    print(f"  Threads: {SYSTEM_CONFIG['num_threads']}")
    
    print("="*60)

if __name__ == "__main__":
    print_config()
