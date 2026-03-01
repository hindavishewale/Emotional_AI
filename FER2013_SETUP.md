# 📸 FER2013 Face Emotion Recognition Setup

## 📥 Step 1: Download FER2013 Dataset

### Option A: Kaggle (Recommended)
1. Go to: **https://www.kaggle.com/datasets/msambare/fer2013**
2. Click "Download" (requires Kaggle account)
3. You'll get: `fer2013.csv` (~60MB)

### Option B: Alternative Source
- Search "FER2013 dataset download" on Google
- Download `fer2013.csv` file

---

## 📂 Step 2: Place Dataset

Create folder and place CSV:

```
EmotionAI_Project/
└── fer2013/
    └── fer2013.csv
```

Or on Google Drive:
```
G:\My Drive\EmotionAI_Project\fer2013\fer2013.csv
```

---

## 🔧 Step 3: Preprocess FER2013

```bash
cd src
python preprocess_face_fer2013.py
```

**Expected output:**
```
Loading FER2013 dataset...
Processed 5000 images...
Processed 10000 images...
...
Loaded ~28,000 face images
Preprocessing Complete!
Training samples: ~22,000
Testing samples: ~6,000
Saved to: models/face_data.pkl
```

**Time:** 2-5 minutes

---

## 🎓 Step 4: Train Face Model

```bash
python train_face_fer2013.py
```

**Expected output:**
```
Training samples: ~22,000
Testing samples: ~6,000
[Training progress...]
Test Accuracy: 0.55-0.65
Model saved to: ../models/face_emotion_model.h5
```

**Time:** 30-60 minutes on CPU

---

## ✅ Step 5: Enable Face in Web App

Once trained, the face section will automatically work!

Re-enable in `dashboard.py` by removing the disabled section.

---

## 📊 Expected Performance

| Model | Accuracy | Notes |
|-------|----------|-------|
| Face (FER2013) | 55-65% | Normal for face emotion |
| Audio (RAVDESS) | 60-75% | Already trained |
| Text (Transformer) | 70-80% | Pre-trained |
| **Fusion (All 3)** | **70-80%** | Best results |

---

## 🎯 FER2013 Dataset Info

- **Total images:** ~35,000
- **Image size:** 48x48 grayscale
- **Emotions:** 7 (mapped to our 8 classes)
- **Format:** CSV with pixel values
- **Size:** ~60MB

### Emotion Mapping:
```
FER2013          →  Our System
─────────────────────────────────
angry            →  angry
disgust          →  disgust
fear             →  fearful
happy            →  happy
sad              →  sad
surprise         →  surprised
neutral          →  neutral
(no calm)        →  calm (not in FER2013)
```

---

## 🚀 Quick Commands

```bash
# 1. Preprocess
cd src
python preprocess_face_fer2013.py

# 2. Train
python train_face_fer2013.py

# 3. Run web app
streamlit run dashboard.py
```

---

## ⚠️ Important Notes

1. **FER2013 doesn't have "calm"** - only 7 emotions
2. **Training takes time** - 30-60 minutes on CPU
3. **Accuracy is lower** - Face emotion is harder than audio
4. **Optional feature** - Your project works without it

---

## 🎓 For Your Project

### With Face Model:
- ✅ 3-modality system (Audio + Face + Text)
- ✅ Complete multimodal fusion
- ✅ More impressive demonstration

### Without Face Model:
- ✅ 2-modality system (Audio + Text)
- ✅ Still fully functional
- ✅ Sufficient for final year project

**Both are acceptable!** Face adds completeness but isn't required.

---

## 📝 Files Created

1. `preprocess_face_fer2013.py` - FER2013 preprocessing
2. `train_face_fer2013.py` - Face model training
3. This guide - Setup instructions

**Download FER2013 and follow the steps above!** 🎉
