# PROJECT DOCUMENTATION - EmotionAI

## 📋 Table of Contents
1. [System Architecture](#system-architecture)
2. [Technical Specifications](#technical-specifications)
3. [Model Details](#model-details)
4. [Dataset Information](#dataset-information)
5. [Performance Metrics](#performance-metrics)
6. [Research Methodology](#research-methodology)

---

## 🏗️ System Architecture

### Overall Pipeline

```
Input Layer (Multimodal)
    ├── Audio Input (.wav files)
    ├── Visual Input (Image/Webcam)
    └── Text Input (String)
           ↓
Feature Extraction Layer
    ├── Audio: MFCC/Mel Spectrogram
    ├── Visual: Face Detection + CNN Features
    └── Text: Transformer Embeddings
           ↓
Model Prediction Layer
    ├── Audio Model: Dense NN / CNN
    ├── Face Model: CNN
    └── Text Model: DistilRoBERTa
           ↓
Fusion Layer
    ├── Weighted Averaging
    └── Neural Network Fusion
           ↓
Output: 8 Emotion Classes + Probabilities
```

### Component Interaction

1. **Preprocessing Module**: Converts raw inputs to model-ready features
2. **Prediction Module**: Individual modality predictions
3. **Fusion Module**: Combines multimodal predictions
4. **Demo Module**: User interface and visualization

---

## 🔧 Technical Specifications

### Hardware Requirements
- **Minimum**: Intel i5 / AMD Ryzen 5, 8GB RAM
- **Recommended**: Intel i7 / AMD Ryzen 7, 16GB RAM
- **Storage**: 5GB free space
- **OS**: Windows 10/11 (64-bit)

### Software Stack
- **Python**: 3.8 - 3.11
- **Deep Learning**: TensorFlow 2.15.0, Keras
- **Audio Processing**: Librosa 0.10.1
- **Computer Vision**: OpenCV 4.8.1
- **NLP**: HuggingFace Transformers 4.36.2
- **ML Utilities**: NumPy, Scikit-learn

---

## 🧠 Model Details

### 1. Audio Model (MFCC + Dense NN)

**Architecture:**
```
Input: (4000,) - Flattened MFCC features
    ↓
Dense(512, relu) → Dropout(0.3)
    ↓
Dense(256, relu) → Dropout(0.3)
    ↓
Dense(128, relu) → Dropout(0.2)
    ↓
Dense(64, relu)
    ↓
Dense(8, softmax)
```

**Parameters:**
- Total params: ~2.5M
- Trainable params: ~2.5M
- Input shape: (40 MFCC × 100 timesteps)

**Training:**
- Optimizer: Adam (lr=0.001)
- Loss: Sparse Categorical Crossentropy
- Batch size: 32
- Early stopping: patience=10

### 2. Audio Model (Spectrogram + CNN)

**Architecture:**
```
Input: (128, 130, 1) - Mel Spectrogram
    ↓
Conv2D(32, 3×3) → BatchNorm → MaxPool(2×2) → Dropout(0.25)
    ↓
Conv2D(64, 3×3) → BatchNorm → MaxPool(2×2) → Dropout(0.25)
    ↓
Conv2D(128, 3×3) → BatchNorm → MaxPool(2×2) → Dropout(0.25)
    ↓
Flatten → Dense(256) → Dropout(0.5)
    ↓
Dense(128) → Dropout(0.3)
    ↓
Dense(8, softmax)
```

**Parameters:**
- Total params: ~1.8M
- Trainable params: ~1.8M
- Input shape: (128 mel bands × 130 timesteps × 1 channel)

### 3. Face Model (CNN)

**Architecture:**
```
Input: (48, 48, 1) - Grayscale Face Image
    ↓
Conv2D(32, 3×3) → BatchNorm → MaxPool(2×2) → Dropout(0.25)
    ↓
Conv2D(64, 3×3) → BatchNorm → MaxPool(2×2) → Dropout(0.25)
    ↓
Conv2D(128, 3×3) → BatchNorm → MaxPool(2×2) → Dropout(0.25)
    ↓
Flatten → Dense(256) → Dropout(0.5)
    ↓
Dense(128) → Dropout(0.3)
    ↓
Dense(8, softmax)
```

**Preprocessing:**
- Face detection: Haar Cascade Classifier
- Resize: 48×48 pixels
- Normalization: [0, 1]
- Grayscale conversion

### 4. Text Model (Transformer)

**Model:** j-hartmann/emotion-english-distilroberta-base

**Architecture:**
- Base: DistilRoBERTa (66M parameters)
- Fine-tuned on emotion classification
- Output: 7 emotion classes (mapped to 8)

**Emotion Mapping:**
```
joy/happiness → happy
sadness → sad
anger → angry
fear → fearful
disgust → disgust
surprise → surprised
neutral → neutral
(calm inferred from context)
```

### 5. Fusion Models

#### A. Weighted Fusion
```python
P_final = w_audio × P_audio + w_face × P_face + w_text × P_text
```
Default weights: [0.4, 0.3, 0.3]

#### B. Neural Fusion
```
Input: Concatenate(P_audio, P_face, P_text) → (24,)
    ↓
Dense(64, relu) → Dropout(0.3)
    ↓
Dense(32, relu) → Dropout(0.2)
    ↓
Dense(8, softmax)
```

---

## 📊 Dataset Information

### RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)

**Statistics:**
- Total files: 1,440 audio files
- Actors: 24 (12 male, 12 female)
- Emotions: 8 classes
- Duration: ~3 seconds per file
- Format: 16-bit WAV, 48kHz
- Size: ~1GB

**Emotion Distribution:**
- Neutral: 180 samples
- Calm: 180 samples
- Happy: 180 samples
- Sad: 180 samples
- Angry: 180 samples
- Fearful: 180 samples
- Disgust: 180 samples
- Surprised: 180 samples

**Filename Format:**
```
Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.wav
Example: 03-01-06-01-02-01-12.wav
         ↑  ↑  ↑  ↑  ↑  ↑  ↑
         |  |  |  |  |  |  Actor 12
         |  |  |  |  |  First repetition
         |  |  |  |  Statement 2
         |  |  |  Normal intensity
         |  |  Fearful (06)
         |  Speech
         Audio-only
```

**Train/Test Split:**
- Training: 80% (1,152 samples)
- Testing: 20% (288 samples)
- Stratified split (balanced classes)

---

## 📈 Performance Metrics

### Expected Results

#### Individual Modality Performance

| Modality | Model Type | Accuracy | Precision | Recall | F1-Score |
|----------|-----------|----------|-----------|--------|----------|
| Audio    | MFCC+DNN  | 60-70%   | 0.62      | 0.60   | 0.61     |
| Audio    | Spec+CNN  | 65-75%   | 0.68      | 0.66   | 0.67     |
| Face     | CNN       | 55-65%   | 0.58      | 0.56   | 0.57     |
| Text     | RoBERTa   | 70-80%   | 0.75      | 0.72   | 0.73     |

#### Fusion Performance

| Fusion Method | Accuracy | Improvement |
|--------------|----------|-------------|
| Weighted     | 72-80%   | +8-12%      |
| Neural       | 75-82%   | +10-15%     |

### Confusion Matrix Analysis

**Common Confusions:**
1. Calm ↔ Neutral (similar acoustic features)
2. Angry ↔ Disgust (similar intensity)
3. Fearful ↔ Surprised (similar arousal)

### Inference Time (CPU)

| Component | Time (ms) |
|-----------|-----------|
| Audio (MFCC) | 150-200 |
| Audio (CNN) | 250-350 |
| Face | 100-150 |
| Text | 200-300 |
| Fusion | 5-10 |
| **Total** | **500-800** |

---

## 🔬 Research Methodology

### 1. Problem Statement

Develop a multimodal emotion recognition system that:
- Achieves >70% accuracy on RAVDESS dataset
- Runs on CPU-only hardware
- Provides real-time inference (<1 second)
- Combines audio, visual, and textual cues

### 2. Hypothesis

**H1:** Multimodal fusion improves emotion recognition accuracy compared to single modalities.

**H2:** Weighted fusion performs comparably to neural fusion with less computational cost.

**H3:** Audio modality contributes most to overall accuracy in speech-based emotion recognition.

### 3. Experimental Design

#### Phase 1: Baseline Models
- Train individual modality models
- Measure baseline performance
- Identify strengths/weaknesses

#### Phase 2: Feature Engineering
- MFCC vs Spectrogram comparison
- Face preprocessing optimization
- Text model selection

#### Phase 3: Fusion Strategies
- Implement weighted fusion
- Train neural fusion model
- Compare performance

#### Phase 4: Evaluation
- Cross-validation
- Confusion matrix analysis
- Real-world testing

### 4. Evaluation Metrics

**Primary Metrics:**
- Accuracy: Overall correctness
- F1-Score: Balance of precision/recall
- Confusion Matrix: Per-class performance

**Secondary Metrics:**
- Inference time
- Model size
- CPU/Memory usage

### 5. Ablation Studies

Test impact of:
- Different fusion weights
- Feature extraction parameters
- Model architectures
- Training hyperparameters

### 6. Limitations

- Dataset size (1,440 samples)
- Acted emotions (not spontaneous)
- English language only
- Controlled recording environment
- Limited age/ethnicity diversity

### 7. Future Work

- Larger datasets (IEMOCAP, MSP-IMPROV)
- Real-time video processing
- Attention mechanisms
- Cross-lingual emotion recognition
- Mobile deployment
- Web interface

---

## 📝 Research Paper Outline

### Suggested Structure

**1. Abstract** (200-250 words)
- Problem statement
- Methodology
- Key results
- Conclusion

**2. Introduction** (2-3 pages)
- Motivation
- Applications
- Challenges
- Contributions

**3. Related Work** (2-3 pages)
- Unimodal emotion recognition
- Multimodal fusion techniques
- Deep learning approaches
- Comparison with existing systems

**4. Methodology** (4-5 pages)
- System architecture
- Audio processing
- Face processing
- Text processing
- Fusion strategies

**5. Experiments** (3-4 pages)
- Dataset description
- Implementation details
- Training procedure
- Evaluation protocol

**6. Results** (3-4 pages)
- Individual modality results
- Fusion results
- Confusion matrices
- Ablation studies
- Comparison with baselines

**7. Discussion** (2-3 pages)
- Analysis of results
- Strengths and limitations
- Practical implications

**8. Conclusion** (1 page)
- Summary
- Future work

**9. References** (2-3 pages)

---

## 📚 Key References

1. Livingstone SR, Russo FA (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). PLoS ONE 13(5): e0196391.

2. Poria S, et al. (2017). A review of affective computing: From unimodal analysis to multimodal fusion. Information Fusion, 37, 98-125.

3. Busso C, et al. (2008). IEMOCAP: Interactive emotional dyadic motion capture database. Language Resources and Evaluation, 42(4), 335-359.

4. Tzirakis P, et al. (2017). End-to-end multimodal emotion recognition using deep neural networks. IEEE Journal of Selected Topics in Signal Processing, 11(8), 1301-1309.

5. Vaswani A, et al. (2017). Attention is all you need. Advances in Neural Information Processing Systems, 30.

---

## 🎓 Academic Integrity

This project is designed for educational purposes. When using in academic work:

1. Cite all datasets and pretrained models
2. Acknowledge open-source libraries
3. Clearly state your contributions
4. Follow your institution's guidelines
5. Share code responsibly

---

**Document Version:** 1.0  
**Last Updated:** 2024  
**Maintained by:** EmotionAI Project Team
