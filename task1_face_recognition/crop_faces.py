import cv2
import os
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from tqdm import tqdm

# ─────────────────────────────────────────
# YOUR PATHS
# ─────────────────────────────────────────
input_folder  = r"F:\internship docs\face detection and rec\with_faces"
output_folder = r"F:\internship docs\face detection and rec\cropped_faces"
os.makedirs(output_folder, exist_ok=True)

# Load Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ─────────────────────────────────────────
# STEP 1 — Crop Faces From Each Frame
# ─────────────────────────────────────────
frames = sorted(os.listdir(input_folder))
print(f"📁 Total frames to process: {len(frames)}")
print(f"⏳ Cropping faces...")

face_count = 0

for frame_file in tqdm(frames, desc="Cropping Faces"):
    img_path = f"{input_folder}/{frame_file}"
    
    # Load image
    image = cv2.imread(img_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Find all face locations in frame
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    # Crop each face found
    for i, (x, y, w, h) in enumerate(faces):
        # Add padding around face
        padding = 20
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = w + 2 * padding
        h = h + 2 * padding
        x2 = min(image.shape[1], x + w)
        y2 = min(image.shape[0], y + h)
        
        # Crop the face
        face_crop = image[y:y2, x:x2]
        
        # Save cropped face
        frame_name = frame_file.replace(".jpg", "")
        save_path  = f"{output_folder}/{frame_name}_face_{i}.jpg"
        
        cv2.imwrite(save_path, face_crop)
        face_count += 1

print(f"\n✅ Cropping Complete!")
print(f"👤 Total faces cropped: {face_count}")
print(f"📁 Saved in: {output_folder}")

# ─────────────────────────────────────────
# STEP 2 — Preview Cropped Faces
# ─────────────────────────────────────────
cropped_faces = sorted(os.listdir(output_folder))
print(f"\n⏳ Loading preview...")

# Show 15 sample cropped faces
sample = cropped_faces[:15]

fig, axes = plt.subplots(3, 5, figsize=(20, 12))
axes = axes.flatten()

for i, face_file in enumerate(sample):
    face_path = f"{output_folder}/{face_file}"
    img = cv2.imread(face_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    axes[i].imshow(img_rgb)
    axes[i].set_title(f"Face {i+1}", fontsize=10)
    axes[i].axis("off")

plt.suptitle(f"✅ Sample Cropped Faces — Total: {face_count}", 
             fontsize=18)
plt.tight_layout()
plt.savefig("cropped_faces_preview.png")
plt.show()

print("✅ Preview complete!")
print("📌 Close popup window to finish!")

# ─────────────────────────────────────────
# STEP 3 — Summary Report
# ─────────────────────────────────────────
print("\n" + "=" * 45)
print("📊 CROPPING SUMMARY REPORT")
print("=" * 45)
print(f"📁 Frames processed:    {len(frames)}")
print(f"👤 Total faces found:   {face_count}")
avg = face_count / len(frames) if len(frames) > 0 else 0
print(f"📊 Avg faces per frame: {avg:.1f}")
print("=" * 45)