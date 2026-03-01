"""
Dataset Verification Script
Checks if real datasets are properly installed
"""

import os

def check_datasets():
    """Verify all required datasets and models"""
    print("="*60)
    print("DATASET & MODEL VERIFICATION")
    print("="*60)
    
    issues = []
    
    # Check RAVDESS audio dataset
    print("\n[1] Checking RAVDESS Audio Dataset...")
    dataset_path = '../dataset' if os.path.exists('../dataset') else 'dataset'
    
    if not os.path.exists(dataset_path):
        print("❌ Dataset folder not found!")
        issues.append("RAVDESS dataset missing")
    else:
        actor_folders = [f for f in os.listdir(dataset_path) 
                        if f.startswith('Actor_') and os.path.isdir(os.path.join(dataset_path, f))]
        
        if len(actor_folders) == 0:
            print("❌ No Actor folders found!")
            print(f"   Expected: {dataset_path}/Actor_01/, Actor_02/, etc.")
            issues.append("RAVDESS Actor folders missing")
        else:
            total_audio = 0
            for actor in actor_folders:
                actor_path = os.path.join(dataset_path, actor)
                wav_files = [f for f in os.listdir(actor_path) if f.endswith('.wav')]
                total_audio += len(wav_files)
            
            print(f"✓ Found {len(actor_folders)} Actor folders")
            print(f"✓ Total audio files: {total_audio}")
            
            if total_audio < 100:
                print("⚠️  Warning: Very few audio files. Expected ~1440 files.")
                issues.append("Incomplete RAVDESS dataset")
    
    # Check trained models
    print("\n[2] Checking Trained Models...")
    models_path = '../models' if os.path.exists('../models') else 'models'
    
    required_models = {
        'audio_mfcc_model.h5': 'Audio MFCC Model',
        'audio_cnn_model.h5': 'Audio CNN Model',
        'face_emotion_model.h5': 'Face Emotion Model'
    }
    
    models_found = 0
    for model_file, model_name in required_models.items():
        model_path = os.path.join(models_path, model_file)
        if os.path.exists(model_path):
            print(f"✓ {model_name}: FOUND")
            models_found += 1
        else:
            print(f"❌ {model_name}: NOT FOUND")
            issues.append(f"{model_name} not trained")
    
    # Check preprocessed data
    print("\n[3] Checking Preprocessed Data...")
    data_files = {
        'audio_mfcc_data.pkl': 'MFCC Features',
        'audio_spectrogram_data.pkl': 'Spectrogram Features'
    }
    
    for data_file, data_name in data_files.items():
        data_path = os.path.join(models_path, data_file)
        if os.path.exists(data_path):
            print(f"✓ {data_name}: FOUND")
        else:
            print(f"○ {data_name}: NOT FOUND (will be created during training)")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    if len(issues) == 0:
        print("✅ All checks passed! System ready.")
        return True
    else:
        print(f"❌ Found {len(issues)} issue(s):\n")
        for i, issue in enumerate(issues, 1):
            print(f"   {i}. {issue}")
        
        print("\n" + "="*60)
        print("REQUIRED ACTIONS")
        print("="*60)
        
        if any("RAVDESS" in issue for issue in issues):
            print("\n📥 DOWNLOAD RAVDESS DATASET:")
            print("   1. Go to: https://zenodo.org/record/1188976")
            print("   2. Download 'Audio-only files' (~1GB)")
            print("   3. Extract all Actor_XX folders to:")
            print(f"      {os.path.abspath(dataset_path)}/")
            print("   4. Structure should be:")
            print("      dataset/")
            print("        ├── Actor_01/")
            print("        ├── Actor_02/")
            print("        └── ... (up to Actor_24)")
        
        if any("Model" in issue for issue in issues):
            print("\n🔧 TRAIN MODELS:")
            print("   Run these commands in order:")
            print("   1. cd src")
            print("   2. python preprocess_audio_mfcc.py")
            print("   3. python train_audio_mfcc.py")
            print("   4. python preprocess_audio_spectrogram.py")
            print("   5. python train_audio_cnn.py")
        
        return False

if __name__ == "__main__":
    check_datasets()
