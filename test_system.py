"""
System Test Script
Verifies that all components are properly installed and functional
"""

import sys
import os

def test_imports():
    """Test if all required libraries are installed"""
    print("="*60)
    print("TESTING LIBRARY IMPORTS")
    print("="*60)
    
    libraries = [
        ('numpy', 'NumPy'),
        ('tensorflow', 'TensorFlow'),
        ('librosa', 'Librosa'),
        ('cv2', 'OpenCV'),
        ('sklearn', 'Scikit-learn'),
        ('transformers', 'HuggingFace Transformers'),
        ('PIL', 'Pillow'),
    ]
    
    failed = []
    
    for module, name in libraries:
        try:
            __import__(module)
            print(f"✓ {name:30s} - OK")
        except ImportError as e:
            print(f"✗ {name:30s} - FAILED")
            failed.append(name)
    
    print("\n" + "="*60)
    if failed:
        print(f"❌ {len(failed)} libraries failed to import:")
        for lib in failed:
            print(f"   - {lib}")
        print("\nRun: pip install -r requirements.txt")
        return False
    else:
        print("✅ All libraries imported successfully!")
        return True

def test_directory_structure():
    """Test if project directories exist"""
    print("\n" + "="*60)
    print("TESTING DIRECTORY STRUCTURE")
    print("="*60)
    
    required_dirs = ['dataset', 'models', 'src']
    
    all_exist = True
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"✓ {dir_name:20s} - EXISTS")
        else:
            print(f"✗ {dir_name:20s} - MISSING")
            all_exist = False
    
    print("\n" + "="*60)
    if all_exist:
        print("✅ All directories exist!")
    else:
        print("❌ Some directories are missing")
    
    return all_exist

def test_source_files():
    """Test if all source files exist"""
    print("\n" + "="*60)
    print("TESTING SOURCE FILES")
    print("="*60)
    
    required_files = [
        'src/preprocess_audio_mfcc.py',
        'src/preprocess_audio_spectrogram.py',
        'src/train_audio_mfcc.py',
        'src/train_audio_cnn.py',
        'src/predict_audio.py',
        'src/face_model.py',
        'src/text_model.py',
        'src/fusion_model.py',
        'src/run_multimodal_demo.py'
    ]
    
    all_exist = True
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✓ {os.path.basename(file_path):35s} - EXISTS")
        else:
            print(f"✗ {os.path.basename(file_path):35s} - MISSING")
            all_exist = False
    
    print("\n" + "="*60)
    if all_exist:
        print("✅ All source files exist!")
    else:
        print("❌ Some source files are missing")
    
    return all_exist

def test_dataset():
    """Test if dataset is available"""
    print("\n" + "="*60)
    print("TESTING DATASET")
    print("="*60)
    
    dataset_path = 'dataset'
    
    if not os.path.exists(dataset_path):
        print("❌ Dataset directory not found")
        return False
    
    # Check for Actor folders
    actor_folders = [f for f in os.listdir(dataset_path) 
                     if f.startswith('Actor_') and os.path.isdir(os.path.join(dataset_path, f))]
    
    if len(actor_folders) == 0:
        print("❌ No Actor folders found in dataset/")
        print("\nPlease download RAVDESS dataset:")
        print("https://zenodo.org/record/1188976")
        return False
    
    print(f"✓ Found {len(actor_folders)} Actor folders")
    
    # Count audio files
    total_files = 0
    for actor in actor_folders:
        actor_path = os.path.join(dataset_path, actor)
        wav_files = [f for f in os.listdir(actor_path) if f.endswith('.wav')]
        total_files += len(wav_files)
    
    print(f"✓ Found {total_files} audio files")
    
    print("\n" + "="*60)
    if total_files > 0:
        print("✅ Dataset is ready!")
        return True
    else:
        print("❌ No audio files found in dataset")
        return False

def test_models():
    """Test if trained models exist"""
    print("\n" + "="*60)
    print("TESTING TRAINED MODELS")
    print("="*60)
    
    models = [
        ('models/audio_mfcc_data.pkl', 'MFCC preprocessed data'),
        ('models/audio_mfcc_model.h5', 'MFCC trained model'),
        ('models/audio_spectrogram_data.pkl', 'Spectrogram preprocessed data'),
        ('models/audio_cnn_model.h5', 'CNN trained model'),
    ]
    
    any_exist = False
    
    for model_path, description in models:
        if os.path.exists(model_path):
            print(f"✓ {description:30s} - EXISTS")
            any_exist = True
        else:
            print(f"○ {description:30s} - NOT TRAINED YET")
    
    print("\n" + "="*60)
    if any_exist:
        print("✅ Some models are trained and ready!")
    else:
        print("ℹ️  No models trained yet. Run training scripts:")
        print("   1. python src/preprocess_audio_mfcc.py")
        print("   2. python src/train_audio_mfcc.py")
    
    return True

def test_text_model():
    """Test text emotion recognition"""
    print("\n" + "="*60)
    print("TESTING TEXT MODEL")
    print("="*60)
    
    try:
        sys.path.insert(0, 'src')
        from text_model import predict_text_emotion
        
        test_text = "I am very happy today"
        print(f"Testing with: '{test_text}'")
        
        emotion, probs = predict_text_emotion(test_text)
        
        if emotion:
            print(f"✓ Predicted emotion: {emotion}")
            print("✅ Text model is working!")
            return True
        else:
            print("❌ Text model failed")
            return False
            
    except Exception as e:
        print(f"❌ Error testing text model: {e}")
        return False

def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("EMOTIONAI PROJECT - SYSTEM TEST")
    print("="*60)
    
    results = []
    
    # Run tests
    results.append(("Library Imports", test_imports()))
    results.append(("Directory Structure", test_directory_structure()))
    results.append(("Source Files", test_source_files()))
    results.append(("Dataset", test_dataset()))
    results.append(("Trained Models", test_models()))
    results.append(("Text Model", test_text_model()))
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    for test_name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{test_name:25s}: {status}")
    
    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)
    
    print("\n" + "="*60)
    print(f"TOTAL: {passed_count}/{total_count} tests passed")
    print("="*60)
    
    if passed_count == total_count:
        print("\n🎉 All tests passed! Your system is ready!")
        print("\nNext steps:")
        print("1. If dataset is ready, train models:")
        print("   cd src")
        print("   python preprocess_audio_mfcc.py")
        print("   python train_audio_mfcc.py")
        print("\n2. Run the demo:")
        print("   python run_multimodal_demo.py interactive")
    else:
        print("\n⚠️  Some tests failed. Please fix the issues above.")
        print("\nCommon fixes:")
        print("- Install libraries: pip install -r requirements.txt")
        print("- Download RAVDESS dataset to dataset/ folder")
        print("- Train models using training scripts")

if __name__ == "__main__":
    main()
