"""
Real-time Audio Recording Module
Captures audio from microphone and saves to temporary file
"""

import sounddevice as sd
import soundfile as sf
import numpy as np
import os
import tempfile

def record_audio(duration=3, sample_rate=22050):
    """
    Record audio from microphone
    
    Args:
        duration: Recording duration in seconds
        sample_rate: Audio sample rate
    
    Returns:
        file_path: Path to saved audio file
    """
    print(f"Recording for {duration} seconds...")
    
    # Record audio
    audio = sd.rec(int(duration * sample_rate), 
                   samplerate=sample_rate, 
                   channels=1, 
                   dtype='float32')
    sd.wait()
    
    # Save to temporary file
    temp_dir = tempfile.gettempdir()
    file_path = os.path.join(temp_dir, 'recorded_audio.wav')
    sf.write(file_path, audio, sample_rate)
    
    print(f"Audio saved to: {file_path}")
    return file_path

if __name__ == "__main__":
    # Test recording
    path = record_audio(duration=3)
    print(f"Test recording saved: {path}")
