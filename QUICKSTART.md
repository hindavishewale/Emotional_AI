# QUICK START GUIDE - EmotionAI_Project

## ⚡ Fast Setup (5 Steps)

### Step 1: Install Dependencies (5-10 minutes)
```bash
pip install -r requirements.txt
```

### Step 2: Download RAVDESS Dataset
- Go to: https://zenodo.org/record/1188976
- Download "Audio-only files" (about 1GB)
- Extract all Actor_XX folders into `dataset/` directory

Your structure should look like:
```
EmotionAI_Project/
├── dataset/
│   ├── Actor_01/
│   ├── Actor_02/
│   └── ... (up to Actor_24)
```

### Step 3: Preprocess Data (2-3 minutes)
```bash
cd src
python preprocess_audio_mfcc.py
```

Expected output: `models/audio_mfcc_data.pkl`

### Step 4: Train Model (5-10 minutes)
```bash
python train_audio_mfcc.py
```

Expected output: `models/audio_mfcc_model.h5`

### Step 5: Run Demo
```bash
python run_multimodal_demo.py interactive
```

---

## 🎯 Test Without Dataset (Text-Only Demo)

If you don't have the dataset yet, you can still test the text model:

```bash
cd src
python text_model.py "I am so happy and excited today!"
```

---

## 📊 Expected Training Results

After training, you should see:
- Training accuracy: 60-75%
- Validation accuracy: 55-70%
- Test accuracy: 55-70%

This is normal for emotion recognition tasks!

---

## 🔥 Common First-Time Issues

### 1. "No module named 'tensorflow'"
```bash
pip install tensorflow==2.15.0
```

### 2. "dataset folder is empty"
- Download RAVDESS dataset
- Extract Actor folders into `dataset/`

### 3. "Model not found"
- Run preprocessing first: `python preprocess_audio_mfcc.py`
- Then train: `python train_audio_mfcc.py`

---

## 🎬 Demo Examples

### Example 1: Text Only
```bash
cd src
python run_multimodal_demo.py none none "I feel amazing today"
```

### Example 2: Audio Only (after training)
```bash
python run_multimodal_demo.py ../dataset/Actor_01/03-01-03-01-01-01-01.wav none none
```

### Example 3: Interactive Mode
```bash
python run_multimodal_demo.py interactive
```

---

## 📈 Project Timeline

- **Week 1**: Setup + Data preprocessing
- **Week 2**: Train audio models
- **Week 3**: Implement face and text models
- **Week 4**: Fusion and testing
- **Week 5**: Demo and documentation
- **Week 6**: Research paper writing

---

## 🎓 For Your Research Paper

### Experiments to Run:

1. **Individual Modality Performance**
   - Audio-only accuracy
   - Face-only accuracy
   - Text-only accuracy

2. **Fusion Comparison**
   - Weighted fusion vs Neural fusion
   - Different weight combinations

3. **Confusion Matrix**
   - Which emotions are confused?
   - Why?

4. **Real-time Performance**
   - Inference time per modality
   - Total system latency

### Figures to Include:

1. System architecture diagram
2. Training accuracy/loss curves
3. Confusion matrices
4. Fusion performance comparison
5. Sample predictions with confidence scores

---

## ✅ Checklist Before Submission

- [ ] All models trained and saved
- [ ] Demo runs successfully
- [ ] README is complete
- [ ] Code is commented
- [ ] Results are documented
- [ ] Research paper draft ready
- [ ] Presentation slides prepared

---

## 🚀 Next Steps After Basic Setup

1. **Improve Audio Model**
   - Try CNN model: `python train_audio_cnn.py`
   - Compare MFCC vs Spectrogram

2. **Add Face Model Training**
   - Collect face dataset (FER2013)
   - Train custom face model

3. **Optimize Fusion**
   - Experiment with different weights
   - Train neural fusion model

4. **Add Features**
   - Real-time video processing
   - Batch prediction mode
   - Web interface

---

**Need Help?** Check README.md for detailed documentation!
