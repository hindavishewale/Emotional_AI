# 🚀 How to Run This Project

## ⚡ Quick Start (5 Steps)

### Step 1: Clone Repository
```bash
git clone https://github.com/hindavishewale/Emotional_AI.git
cd Emotional_AI
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Download Datasets

**RAVDESS Audio Dataset:**
- Download from: https://zenodo.org/record/1188976
- Extract all `Actor_XX` folders to `dataset/` directory

**FER2013 Face Dataset:**
- Download from: https://www.kaggle.com/datasets/msambare/fer2013
- Extract to `fer2013/train/` and `fer2013/test/`

### Step 4: Train Models
```bash
cd src

# Train Audio Model
python preprocess_audio_mfcc.py
python train_audio_mfcc.py

# Train Face Model
python preprocess_face_images.py
python train_face_fer2013.py
```

### Step 5: Run Web App
```bash
streamlit run dashboard.py
```

Open browser at: **http://localhost:8501**

---

## 🎯 Test Individual Models

### Audio Emotion
```bash
cd src
python predict_audio.py path/to/audio.wav mfcc
```

### Face Emotion
```bash
python face_model.py path/to/image.jpg
```

### Text Emotion
```bash
python text_model.py "I am so happy today!"
```

---

## 📊 Expected Results

- **Audio Model**: 60-70% accuracy
- **Face Model**: 52-58% accuracy
- **Text Model**: 70-80% accuracy
- **Fusion**: 72-82% accuracy

---

## ⏱️ Training Time

- Audio MFCC: 5-10 minutes
- Audio CNN: 15-30 minutes
- Face Model: 30-60 minutes

---

## 🆘 Troubleshooting

**Issue: Module not found**
```bash
pip install -r requirements.txt
```

**Issue: Dataset not found**
- Ensure datasets are in correct folders
- Check paths in preprocessing scripts

**Issue: Model not found**
- Train models first before running web app

---

## 📝 Notes

- Models are trained on CPU (no GPU required)
- Datasets are NOT included in repository (too large)
- Train models using provided scripts
- Web app requires trained models to work

---

**For detailed documentation, see [README.md](README.md)**
