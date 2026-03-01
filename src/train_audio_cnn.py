"""
Train CNN on Mel Spectrograms
Trains a convolutional neural network for audio emotion recognition
"""

import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

def build_cnn_model(input_shape, num_classes):
    """Build CNN for mel spectrogram features"""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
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
    plt.savefig('models/cnn_training_history.png')
    print("Training history saved to: models/cnn_training_history.png")
    plt.close()

def train_model():
    """Main training pipeline"""
    # Load preprocessed data
    if not os.path.exists('models/audio_spectrogram_data.pkl'):
        print("Error: Preprocessed data not found!")
        print("Run preprocess_audio_spectrogram.py first")
        return
    
    with open('models/audio_spectrogram_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    emotion_map = data['emotion_map']
    
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Spectrogram shape: {X_train.shape[1:]}")
    print(f"Number of classes: {len(emotion_map)}")
    
    # Build model
    model = build_cnn_model(X_train.shape[1:], len(emotion_map))
    model.summary()
    
    # Train model
    print("\nTraining model...")
    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True
    )
    
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7
    )
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=100,
        batch_size=32,
        callbacks=[early_stop, reduce_lr],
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
    model.save('models/audio_cnn_model.h5')
    print("\nModel saved to: models/audio_cnn_model.h5")
    
    # Plot training history
    plot_training_history(history)

if __name__ == "__main__":
    train_model()
