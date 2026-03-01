"""
Sample Data Generator
Creates synthetic data for testing the system without RAVDESS dataset
"""

import numpy as np
import os
import pickle

# Emotion labels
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

def generate_sample_mfcc_data(num_samples=200):
    """
    Generate synthetic MFCC data for testing
    
    Args:
        num_samples: Number of samples to generate
    """
    print("Generating sample MFCC data...")
    
    # MFCC features: 40 coefficients × 100 timesteps = 4000 features
    feature_dim = 4000
    num_classes = 8
    
    # Generate random features with some structure
    X = np.random.randn(num_samples, feature_dim).astype('float32')
    
    # Generate balanced labels
    y = np.repeat(np.arange(num_classes), num_samples // num_classes)
    
    # Add some class-specific patterns (to make it learnable)
    for i in range(num_classes):
        mask = y == i
        X[mask] += np.random.randn(feature_dim) * 0.5  # Class-specific offset
    
    # Shuffle
    indices = np.random.permutation(num_samples)
    X = X[indices]
    y = y[indices]
    
    # Split into train/test
    split_idx = int(0.8 * num_samples)
    X_train = X[:split_idx]
    X_test = X[split_idx:]
    y_train = y[:split_idx]
    y_test = y[split_idx:]
    
    # Create emotion mapping
    emotion_to_int = {code: idx for idx, code in enumerate(sorted(EMOTIONS.keys()))}
    
    # Save data
    os.makedirs('models', exist_ok=True)
    
    data = {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'emotion_map': EMOTIONS,
        'emotion_to_int': emotion_to_int
    }
    
    with open('models/audio_mfcc_data.pkl', 'wb') as f:
        pickle.dump(data, f)
    
    print(f"✓ Generated {num_samples} MFCC samples")
    print(f"  Training: {len(X_train)} samples")
    print(f"  Testing: {len(X_test)} samples")
    print(f"  Saved to: models/audio_mfcc_data.pkl")

def generate_sample_spectrogram_data(num_samples=200):
    """
    Generate synthetic spectrogram data for testing
    
    Args:
        num_samples: Number of samples to generate
    """
    print("\nGenerating sample spectrogram data...")
    
    # Spectrogram shape: 128 mel bands × 130 timesteps × 1 channel
    height, width, channels = 128, 130, 1
    num_classes = 8
    
    # Generate random spectrograms
    X = np.random.randn(num_samples, height, width, channels).astype('float32')
    
    # Generate balanced labels
    y = np.repeat(np.arange(num_classes), num_samples // num_classes)
    
    # Add some class-specific patterns
    for i in range(num_classes):
        mask = y == i
        X[mask] += np.random.randn(height, width, channels) * 0.3
    
    # Shuffle
    indices = np.random.permutation(num_samples)
    X = X[indices]
    y = y[indices]
    
    # Split into train/test
    split_idx = int(0.8 * num_samples)
    X_train = X[:split_idx]
    X_test = X[split_idx:]
    y_train = y[:split_idx]
    y_test = y[split_idx:]
    
    # Create emotion mapping
    emotion_to_int = {code: idx for idx, code in enumerate(sorted(EMOTIONS.keys()))}
    
    # Save data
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
    
    print(f"✓ Generated {num_samples} spectrogram samples")
    print(f"  Training: {len(X_train)} samples")
    print(f"  Testing: {len(X_test)} samples")
    print(f"  Saved to: models/audio_spectrogram_data.pkl")

def generate_sample_audio_file():
    """
    Generate a sample audio file for testing
    Note: Requires soundfile library
    """
    try:
        import soundfile as sf
        
        print("\nGenerating sample audio file...")
        
        # Generate 3 seconds of random audio at 22050 Hz
        duration = 3
        sample_rate = 22050
        samples = int(duration * sample_rate)
        
        # Generate audio (white noise with some structure)
        audio = np.random.randn(samples) * 0.1
        
        # Add some frequency components
        t = np.linspace(0, duration, samples)
        audio += 0.2 * np.sin(2 * np.pi * 440 * t)  # A4 note
        audio += 0.1 * np.sin(2 * np.pi * 880 * t)  # A5 note
        
        # Normalize
        audio = audio / np.max(np.abs(audio))
        
        # Save
        os.makedirs('dataset/sample', exist_ok=True)
        output_path = 'dataset/sample/test_audio.wav'
        sf.write(output_path, audio, sample_rate)
        
        print(f"✓ Generated sample audio file")
        print(f"  Saved to: {output_path}")
        
    except ImportError:
        print("⚠ soundfile not installed. Skipping audio file generation.")
        print("  Install with: pip install soundfile")

def generate_sample_image():
    """
    Generate a sample face image for testing
    """
    try:
        from PIL import Image
        
        print("\nGenerating sample face image...")
        
        # Create a simple grayscale face-like pattern
        size = 200
        img = np.zeros((size, size), dtype=np.uint8)
        
        # Face oval
        y, x = np.ogrid[:size, :size]
        center_y, center_x = size // 2, size // 2
        mask = ((x - center_x)**2 / (size//3)**2 + (y - center_y)**2 / (size//2.5)**2) <= 1
        img[mask] = 200
        
        # Eyes
        eye_y = size // 3
        left_eye_x = size // 3
        right_eye_x = 2 * size // 3
        eye_radius = size // 15
        
        for eye_x in [left_eye_x, right_eye_x]:
            eye_mask = ((x - eye_x)**2 + (y - eye_y)**2) <= eye_radius**2
            img[eye_mask] = 50
        
        # Mouth (smile)
        mouth_y = 2 * size // 3
        for i in range(size // 3, 2 * size // 3):
            mouth_curve = int(mouth_y + (i - size // 2)**2 / 200)
            if mouth_curve < size:
                img[mouth_curve, i] = 50
        
        # Save
        os.makedirs('dataset/sample', exist_ok=True)
        output_path = 'dataset/sample/test_face.jpg'
        Image.fromarray(img).save(output_path)
        
        print(f"✓ Generated sample face image")
        print(f"  Saved to: {output_path}")
        
    except ImportError:
        print("⚠ PIL not installed. Skipping image generation.")

def main():
    """Generate all sample data"""
    print("="*60)
    print("SAMPLE DATA GENERATOR")
    print("="*60)
    print("\nThis script generates synthetic data for testing")
    print("without downloading the full RAVDESS dataset.\n")
    
    choice = input("Generate sample data? (y/n): ").strip().lower()
    
    if choice != 'y':
        print("Cancelled.")
        return
    
    # Generate MFCC data
    generate_sample_mfcc_data(num_samples=200)
    
    # Generate spectrogram data
    generate_sample_spectrogram_data(num_samples=200)
    
    # Generate sample files
    generate_sample_audio_file()
    generate_sample_image()
    
    print("\n" + "="*60)
    print("SAMPLE DATA GENERATION COMPLETE")
    print("="*60)
    print("\nYou can now:")
    print("1. Train models with sample data:")
    print("   cd src")
    print("   python train_audio_mfcc.py")
    print("\n2. Test predictions:")
    print("   python predict_audio.py ../dataset/sample/test_audio.wav mfcc")
    print("\n3. Test face model:")
    print("   python face_model.py ../dataset/sample/test_face.jpg")
    print("\nNote: Models trained on synthetic data will have")
    print("      random performance. Use real RAVDESS data for")
    print("      actual research results.")

if __name__ == "__main__":
    main()
