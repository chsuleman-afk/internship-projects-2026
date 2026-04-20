import os
import cv2
from pathlib import Path

def filter_faces(input_dir, output_with_faces, output_without_faces):
    """
    Filter images into two folders: those with faces and those without.
    """
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    os.makedirs(output_with_faces, exist_ok=True)
    os.makedirs(output_without_faces, exist_ok=True)
    
    for img_file in os.listdir(input_dir):
        img_path = os.path.join(input_dir, img_file)
        img = cv2.imread(img_path)
        
        if img is None:
            continue
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            cv2.imwrite(os.path.join(output_with_faces, img_file), img)
        else:
            cv2.imwrite(os.path.join(output_without_faces, img_file), img)

# Usage
filter_faces(
    input_dir='./frames_output',
    output_with_faces='./with_faces',
    output_without_faces='./without_faces'
)

# Measure the number of files in each folder
with_faces_count = len(os.listdir('./with_faces'))
without_faces_count = len(os.listdir('./without_faces'))

print(f"Files with faces: {with_faces_count}")
print(f"Files without faces: {without_faces_count}")