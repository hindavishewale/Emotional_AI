"""
Train Dense Neural Network on MFCC Features
Trains a fully connected network for audio emotion recognition
"""

import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

def build_mfcc_model(input_shape, num_classes):
    """Build dense neural network for MFCC features"""
    model = keras.Sequential([
        layers.Input(shape=(input_shape,)),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def plot_training_history(history):
    """Plot training and validation accuracy/loss"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('../models/mfcc_training_history.png')
    print("Training history saved to: ../models/mfcc_training_history.png")
    plt.close()

def train_model():
    """Main training pipeline"""
    # Load preprocessed data
    data_path = '../models/audio_mfcc_data.pkl' if os.path.exists('../models/audio_mfcc_data.pkl') else 'models/audio_mfcc_data.pkl'
    if not os.path.exists(data_path):
        print("Error: Preprocessed data not found!")
        print("Run preprocess_audio_mfcc.py first")
        return
    
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    emotion_map = data['emotion_map']
    
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Feature dimension: {X_train.shape[1]}")
    print(f"Number of classes: {len(emotion_map)}")
    
    # Build model
    model = build_mfcc_model(X_train.shape[1], len(emotion_map))
    model.summary()
    
    # Train model
    print("\nTraining model...")
    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=100,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )
    
    # Evaluate model
    print("\nEvaluating model...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Predictions
    y_pred = np.argmax(model.predict(X_test), axis=1)
    
    # Classification report
    emotion_labels = [emotion_map[f'{i+1:02d}'] for i in range(len(emotion_map))]
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=emotion_labels))
    
    # Save model
    os.makedirs('../models', exist_ok=True)
    model.save('../models/audio_mfcc_model.h5')
    print("\nModel saved to: ../models/audio_mfcc_model.h5")
    
    # Plot training history
    plot_training_history(history)

if __name__ == "__main__":
    train_model()
