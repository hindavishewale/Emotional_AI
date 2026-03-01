"""
Text Emotion Recognition Model
Detects emotion from text using HuggingFace transformers
"""

import numpy as np
from transformers import pipeline
import warnings
warnings.filterwarnings('ignore')

# Emotion labels (matching audio and face models)
EMOTION_LABELS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

# Emotion mapping from transformer output to our labels
EMOTION_MAPPING = {
    'joy': 'happy',
    'happiness': 'happy',
    'sadness': 'sad',
    'anger': 'angry',
    'fear': 'fearful',
    'disgust': 'disgust',
    'surprise': 'surprised',
    'neutral': 'neutral',
    'love': 'happy',
    'excitement': 'happy',
    'calm': 'calm',
    'contentment': 'calm'
}

def map_to_standard_emotions(emotion_results):
    """Map transformer emotions to our 8 standard emotions"""
    # Initialize probabilities
    emotion_probs = {label: 0.0 for label in EMOTION_LABELS}
    
    # Aggregate scores
    for result in emotion_results:
        label = result['label'].lower()
        score = result['score']
        
        # Map to standard emotion
        mapped_emotion = None
        for key, value in EMOTION_MAPPING.items():
            if key in label:
                mapped_emotion = value
                break
        
        if mapped_emotion:
            emotion_probs[mapped_emotion] += score
    
    # Normalize to sum to 1
    total = sum(emotion_probs.values())
    if total > 0:
        emotion_probs = {k: v/total for k, v in emotion_probs.items()}
    else:
        # Default to neutral if no match
        emotion_probs['neutral'] = 1.0
    
    # Convert to array
    probs = np.array([emotion_probs[label] for label in EMOTION_LABELS])
    
    return probs

def predict_text_emotion(text):
    """
    Predict emotion from text using HuggingFace transformer
    
    Args:
        text: Input text string
    
    Returns:
        emotion: Predicted emotion label
        probabilities: Probability distribution
    """
    if not text or len(text.strip()) == 0:
        print("Error: Empty text input!")
        return None, None
    
    print(f"Analyzing text: '{text}'")
    
    try:
        # Load emotion classification pipeline
        classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            return_all_scores=True,
            device=-1  # CPU only
        )
        
        # Get predictions
        results = classifier(text)[0]
        
        # Map to our emotion labels
        probabilities = map_to_standard_emotions(results)
        
        # Get predicted emotion
        predicted_class = np.argmax(probabilities)
        predicted_emotion = EMOTION_LABELS[predicted_class]
        
        return predicted_emotion, probabilities
        
    except Exception as e:
        print(f"Error in text emotion prediction: {e}")
        print("Using fallback method...")
        
        # Simple fallback based on keywords
        text_lower = text.lower()
        
        if any(word in text_lower for word in ['happy', 'joy', 'great', 'wonderful', 'excellent']):
            emotion = 'happy'
        elif any(word in text_lower for word in ['sad', 'unhappy', 'depressed', 'miserable']):
            emotion = 'sad'
        elif any(word in text_lower for word in ['angry', 'mad', 'furious', 'annoyed']):
            emotion = 'angry'
        elif any(word in text_lower for word in ['fear', 'scared', 'afraid', 'terrified']):
            emotion = 'fearful'
        elif any(word in text_lower for word in ['disgust', 'gross', 'yuck']):
            emotion = 'disgust'
        elif any(word in text_lower for word in ['surprise', 'wow', 'amazing', 'shocked']):
            emotion = 'surprised'
        elif any(word in text_lower for word in ['calm', 'peaceful', 'relaxed']):
            emotion = 'calm'
        else:
            emotion = 'neutral'
        
        # Create probability distribution
        probabilities = np.zeros(len(EMOTION_LABELS))
        probabilities[EMOTION_LABELS.index(emotion)] = 0.8
        probabilities += 0.2 / len(EMOTION_LABELS)  # Add small probability to others
        probabilities /= probabilities.sum()
        
        return emotion, probabilities

def predict_text(text):
    """
    Main function to predict text emotion
    
    Args:
        text: Input text string
    """
    emotion, probs = predict_text_emotion(text)
    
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
        print("Usage: python text_model.py <text>")
        print('Example: python text_model.py "I am so happy today!"')
        sys.exit(1)
    
    text = ' '.join(sys.argv[1:])
    predict_text(text)
