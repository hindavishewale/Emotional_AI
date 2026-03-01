"""
Real-time Face Capture Module
Captures face from webcam and saves to temporary file
"""

import cv2
import os
import tempfile

def capture_face():
    """
    Capture face from webcam
    
    Returns:
        file_path: Path to saved face image
    """
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Cannot open webcam")
        return None
    
    print("Webcam opened. Press SPACE to capture, ESC to cancel")
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    captured_frame = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect faces
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        
        # Draw rectangles
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        cv2.imshow('Webcam - Press SPACE to capture', frame)
        
        key = cv2.waitKey(1)
        if key == 27:  # ESC
            break
        elif key == 32:  # SPACE
            captured_frame = frame
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    if captured_frame is None:
        return None
    
    # Save to temporary file
    temp_dir = tempfile.gettempdir()
    file_path = os.path.join(temp_dir, 'captured_face.jpg')
    cv2.imwrite(file_path, captured_frame)
    
    print(f"Face captured and saved to: {file_path}")
    return file_path

if __name__ == "__main__":
    # Test capture
    path = capture_face()
    if path:
        print(f"Test capture saved: {path}")
