"""
Multimodal Fusion Model
Combines predictions from audio, face, and text models
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Emotion labels
EMOTION_LABELS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

def weighted_fusion(audio_probs, face_probs, text_probs, weights=None):
    """
    Weighted average fusion of multimodal predictions
    
    Args:
        audio_probs: Audio model probabilities (8,)
        face_probs: Face model probabilities (8,)
        text_probs: Text model probabilities (8,)
        weights: Fusion weights [audio_weight, face_weight, text_weight]
    
    Returns:
        fused_probs: Combined probability distribution
    """
    if weights is None:
        weights = [0.4, 0.3, 0.3]  # Default weights
    
    # Normalize weights
    weights = np.array(weights)
    weights = weights / weights.sum()
    
    # Combine predictions
    fused_probs = (
        weights[0] * audio_probs +
        weights[1] * face_probs +
        weights[2] * text_probs
    )
    
    # Normalize
    fused_probs = fused_probs / fused_probs.sum()
    
    return fused_probs

def build_fusion_network(input_dim=8, num_classes=8):
    """
    Build neural network for fusion
    
    Args:
        input_dim: Dimension of each modality (8 emotions)
        num_classes: Number of output classes (8 emotions)
    """
    # Three inputs for three modalities
    audio_input = layers.Input(shape=(input_dim,), name='audio_input')
    face_input = layers.Input(shape=(input_dim,), name='face_input')
    text_input = layers.Input(shape=(input_dim,), name='text_input')
    
    # Concatenate all inputs
    concatenated = layers.Concatenate()([audio_input, face_input, text_input])
    
    # Fusion layers
    x = layers.Dense(64, activation='relu')(concatenated)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    output = layers.Dense(num_classes, activation='softmax')(x)
    
    # Build model
    model = keras.Model(
        inputs=[audio_input, face_input, text_input],
        outputs=output
    )
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def neural_fusion(audio_probs, face_probs, text_probs, model_path='models/fusion_model.h5'):
    """
    Neural network fusion of multimodal predictions
    
    Args:
        audio_probs: Audio model probabilities
        face_probs: Face model probabilities
        text_probs: Text model probabilities
        model_path: Path to trained fusion model
    
    Returns:
        fused_probs: Combined probability distribution
    """
    import os
    
    if not os.path.exists(model_path):
        print("Warning: Fusion model not found. Using weighted fusion instead.")
        return weighted_fusion(audio_probs, face_probs, text_probs)
    
    # Load fusion model
    model = keras.models.load_model(model_path)
    
    # Prepare inputs
    audio_input = audio_probs.reshape(1, -1)
    face_input = face_probs.reshape(1, -1)
    text_input = text_probs.reshape(1, -1)
    
    # Predict
    fused_probs = model.predict(
        [audio_input, face_input, text_input],
        verbose=0
    )[0]
    
    return fused_probs

def fuse_predictions(audio_probs, face_probs, text_probs, method='weighted', weights=None):
    """
    Main fusion function
    
    Args:
        audio_probs: Audio model probabilities (8,)
        face_probs: Face model probabilities (8,)
        text_probs: Text model probabilities (8,)
        method: 'weighted' or 'neural'
        weights: Custom weights for weighted fusion [audio, face, text]
    
    Returns:
        emotion: Final predicted emotion
        probabilities: Final probability distribution
    """
    # Ensure inputs are numpy arrays
    audio_probs = np.array(audio_probs)
    face_probs = np.array(face_probs)
    text_probs = np.array(text_probs)
    
    # Apply fusion
    if method == 'weighted':
        fused_probs = weighted_fusion(audio_probs, face_probs, text_probs, weights)
    elif method == 'neural':
        fused_probs = neural_fusion(audio_probs, face_probs, text_probs)
    else:
        print(f"Unknown fusion method: {method}. Using weighted fusion.")
        fused_probs = weighted_fusion(audio_probs, face_probs, text_probs, weights)
    
    # Get final emotion
    predicted_class = np.argmax(fused_probs)
    predicted_emotion = EMOTION_LABELS[predicted_class]
    
    return predicted_emotion, fused_probs

def display_fusion_results(audio_emotion, audio_probs, 
                          face_emotion, face_probs,
                          text_emotion, text_probs,
                          final_emotion, final_probs):
    """Display comprehensive fusion results"""
    print("\n" + "="*60)
    print("MULTIMODAL EMOTION RECOGNITION RESULTS")
    print("="*60)
    
    print("\n--- Individual Modality Predictions ---")
    print(f"Audio Emotion:  {audio_emotion.upper():12s} (Confidence: {np.max(audio_probs):.2%})")
    print(f"Face Emotion:   {face_emotion.upper():12s} (Confidence: {np.max(face_probs):.2%})")
    print(f"Text Emotion:   {text_emotion.upper():12s} (Confidence: {np.max(text_probs):.2%})")
    
    print("\n--- Final Fused Prediction ---")
    print(f"FINAL EMOTION:  {final_emotion.upper():12s} (Confidence: {np.max(final_probs):.2%})")
    
    print("\n--- Final Probability Distribution ---")
    for label, prob in zip(EMOTION_LABELS, final_probs):
        bar = '█' * int(prob * 50)
        print(f"{label:12s}: {prob:.2%} {bar}")
    
    print("="*60)

if __name__ == "__main__":
    # Demo: Test fusion with sample probabilities
    print("Testing Fusion Model with Sample Data\n")
    
    # Sample probabilities (8 emotions each)
    audio_probs = np.array([0.1, 0.05, 0.6, 0.1, 0.05, 0.05, 0.025, 0.025])  # Happy
    face_probs = np.array([0.1, 0.1, 0.5, 0.1, 0.1, 0.05, 0.025, 0.025])     # Happy
    text_probs = np.array([0.05, 0.05, 0.7, 0.05, 0.05, 0.05, 0.025, 0.025]) # Happy
    
    # Test weighted fusion
    print("Method 1: Weighted Fusion")
    final_emotion, final_probs = fuse_predictions(
        audio_probs, face_probs, text_probs,
        method='weighted',
        weights=[0.4, 0.3, 0.3]
    )
    
    display_fusion_results(
        'happy', audio_probs,
        'happy', face_probs,
        'happy', text_probs,
        final_emotion, final_probs
    )
