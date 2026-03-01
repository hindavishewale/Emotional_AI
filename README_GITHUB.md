# 🎭 Emotional AI - Multimodal Emotion Recognition System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-orange)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A deep learning-based multimodal emotion recognition system that detects human emotions using **Audio**, **Face**, and **Text** inputs with AI-powered fusion.

![System Demo](assets/demo_screenshot.png)

## 🌟 Features

- 🎵 **Audio Emotion Recognition** - MFCC & CNN-based models trained on RAVDESS dataset
- 😊 **Face Emotion Recognition** - CNN model trained on FER2013 dataset
- 📝 **Text Emotion Recognition** - Transformer-based model (DistilRoBERTa)
- 🔀 **Multimodal Fusion** - Weighted & Neural network fusion strategies
- 🌐 **Real-time Web Interface** - Interactive Streamlit dashboard
- 🎙️ **Live Audio Recording** - Record from microphone
- 📷 **Webcam Capture** - Real-time face emotion detection
- 📊 **Emotion Timeline** - Track predictions over session

## 🎯 Emotion Classes

The system recognizes **8 emotions**:
- 😐 Neutral
- 😌 Calm
- 😊 Happy
- 😢 Sad
- 😠 Angry
- 😨 Fearful
- 🤢 Disgust
- 😲 Surprised

## 🏗️ System Architecture

```
┌─────────────────────────────────────────┐
│         Input Layer (Multimodal)        │
│  Audio (.wav) | Face (image) | Text     │
└─────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────┐
│       Feature Extraction Layer          │
│  MFCC/Spectrogram | CNN | Transformer   │
└─────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────┐
│        Model Prediction Layer           │
│  Dense NN/CNN | CNN | DistilRoBERTa     │
└─────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────┐
│           Fusion Layer                  │
│  Weighted Averaging | Neural Fusion     │
└─────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────┐
│  Output: 8 Emotions + Probabilities     │
└─────────────────────────────────────────┘
```

## 📊 Performance

| Model | Accuracy | Dataset |
|-------|----------|---------|
| Audio (MFCC) | 60-70% | RAVDESS |
| Audio (CNN) | 65-75% | RAVDESS |
| Face (CNN) | 52-58% | FER2013 |
| Text (Transformer) | 70-80% | Pre-trained |
| **Multimodal Fusion** | **72-82%** | Combined |

## 🚀 Quick Start

### 1. Clone Repository

```bash
git clone https://github.com/hindavishewale/Emotional_AI.git
cd Emotional_AI
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download Datasets

**RAVDESS (Audio):**
- Download from: https://zenodo.org/record/1188976
- Extract to: `dataset/Actor_01/`, `dataset/Actor_02/`, etc.

**FER2013 (Face):**
- Download from: https://www.kaggle.com/datasets/msambare/fer2013
- Extract to: `fer2013/train/` and `fer2013/test/`

### 4. Train Models

```bash
cd src

# Train Audio Model (MFCC)
python preprocess_audio_mfcc.py
python train_audio_mfcc.py

# Train Face Model
python preprocess_face_images.py
python train_face_fer2013.py
```

### 5. Run Web Application

```bash
streamlit run dashboard.py
```

Open browser at: `http://localhost:8501`

## 📁 Project Structure

```
Emotional_AI/
├── src/
│   ├── preprocess_audio_mfcc.py       # MFCC preprocessing
│   ├── preprocess_audio_spectrogram.py # Spectrogram preprocessing
│   ├── train_audio_mfcc.py            # Train MFCC model
│   ├── train_audio_cnn.py             # Train CNN model
│   ├── predict_audio.py               # Audio prediction
│   ├── preprocess_face_images.py      # Face preprocessing
│   ├── train_face_fer2013.py          # Train face model
│   ├── face_model.py                  # Face prediction
│   ├── text_model.py                  # Text prediction
│   ├── fusion_model.py                # Multimodal fusion
│   ├── dashboard.py                   # Streamlit web app
│   ├── realtime_audio.py              # Microphone recording
│   ├── realtime_face.py               # Webcam capture
│   ├── ui_utils.py                    # UI components
│   └── config.py                      # Configuration
├── models/                            # Trained models (not in repo)
├── dataset/                           # RAVDESS dataset (not in repo)
├── fer2013/                           # FER2013 dataset (not in repo)
├── requirements.txt                   # Dependencies
├── README.md                          # This file
├── QUICKSTART.md                      # Quick setup guide
├── DOCUMENTATION.md                   # Technical documentation
└── .gitignore                         # Git ignore rules
```

## 🎬 Usage Examples

### Command Line

```bash
# Test Audio Model
python predict_audio.py audio.wav mfcc

# Test Face Model
python face_model.py image.jpg

# Test Text Model
python text_model.py "I am so happy today!"
```

### Web Interface

1. **Upload Audio** - Upload .wav file or record from microphone
2. **Upload Face** - Upload image or capture from webcam
3. **Enter Text** - Type your message
4. **Fuse Predictions** - Combine all modalities for final result

## 🔧 Configuration

Edit `src/config.py` to customize:
- Emotion labels
- Model parameters
- Fusion weights
- File paths

## 📚 Datasets

### RAVDESS
- **Size:** 1,440 audio files
- **Actors:** 24 (12 male, 12 female)
- **Emotions:** 8 classes
- **Format:** 16-bit WAV, 48kHz

### FER2013
- **Size:** ~35,000 face images
- **Resolution:** 48x48 grayscale
- **Emotions:** 7 classes (mapped to 8)
- **Format:** Images in folders

## 🛠️ Technologies Used

- **Deep Learning:** TensorFlow, Keras
- **Audio Processing:** Librosa
- **Computer Vision:** OpenCV
- **NLP:** HuggingFace Transformers
- **Web Framework:** Streamlit
- **Data Science:** NumPy, Pandas, Scikit-learn

## 📈 Model Details

### Audio Model (MFCC + Dense NN)
- Input: 40 MFCC coefficients × 100 timesteps
- Architecture: Dense layers (512→256→128→64→8)
- Parameters: ~2.5M

### Audio Model (Spectrogram + CNN)
- Input: 128×130 mel spectrogram
- Architecture: 3 Conv blocks + Dense layers
- Parameters: ~1.8M

### Face Model (CNN)
- Input: 48×48 grayscale image
- Architecture: 3 Conv blocks + Dense layers
- Parameters: ~1.3M

### Text Model (DistilRoBERTa)
- Pre-trained transformer model
- Fine-tuned on emotion classification
- Parameters: 66M (frozen)

## 🎓 Research & Citation

This project is suitable for:
- Final year projects
- Research papers
- Conference presentations
- Portfolio demonstrations

If you use this project in your research, please cite:

```bibtex
@misc{emotionalai2024,
  title={Multimodal Emotion Recognition System},
  author={Hindavi Shewale},
  year={2024},
  publisher={GitHub},
  url={https://github.com/hindavishewale/Emotional_AI}
}
```

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **RAVDESS Dataset:** Livingstone & Russo (2018)
- **FER2013 Dataset:** Kaggle community
- **HuggingFace:** Pre-trained transformer models
- **TensorFlow & Keras:** Deep learning framework
- **OpenCV:** Computer vision library

## 📧 Contact

**Hindavi Shewale**
- GitHub: [@hindavishewale](https://github.com/hindavishewale)
- Project Link: [https://github.com/hindavishewale/Emotional_AI](https://github.com/hindavishewale/Emotional_AI)

## 🌟 Star History

If you find this project useful, please consider giving it a ⭐!

---

**Made with ❤️ for emotion recognition research**
