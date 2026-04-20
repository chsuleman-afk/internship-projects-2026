from deepface import DeepFace
import cv2
import os
import numpy as np
import pickle
import matplotlib.pyplot as plt
from tqdm import tqdm

# ─────────────────────────────────────────
# YOUR PATHS
# ─────────────────────────────────────────
cropped_folder = r"F:\internship docs\face detection and rec\cropped_faces"
save_path      = r"F:\internship docs\face detection and rec\embeddings.pkl"

faces = sorted(os.listdir(cropped_folder))
print(f"👤 Total cropped faces: {len(faces)}")
print(f"⏳ Creating embeddings using DeepFace...")

# ─────────────────────────────────────────
# STEP 1 — Create Embeddings
# ─────────────────────────────────────────
embeddings = []
filenames  = []
failed     = 0

for face_file in tqdm(faces, desc="Creating Embeddings"):
    face_path = f"{cropped_folder}/{face_file}"

    try:
        # DeepFace creates 128 numbers for each face
        result = DeepFace.represent(
            img_path    = face_path,
            model_name  = "Facenet",
            enforce_detection = False
        )

        if result:
            embedding = result[0]["embedding"]
            embeddings.append(embedding)
            filenames.append(face_file)

    except Exception as e:
        failed += 1
        continue

embeddings = np.array(embeddings)

print(f"\n✅ Embeddings Complete!")
print(f"✅ Successful: {len(embeddings)}")
print(f"❌ Failed:     {failed}")
print(f"📐 Shape:      {embeddings.shape}")

# ─────────────────────────────────────────
# STEP 2 — Save Embeddings
# ─────────────────────────────────────────
save_data = {
    "embeddings": embeddings,
    "filenames":  filenames
}

with open(save_path, "wb") as f:
    pickle.dump(save_data, f)

print(f"\n✅ Embeddings saved to: {save_path}")

# ─────────────────────────────────────────
# STEP 3 — Summary Report
# ─────────────────────────────────────────
print("\n" + "=" * 45)
print("📊 EMBEDDING SUMMARY REPORT")
print("=" * 45)
print(f"👤 Total faces processed: {len(faces)}")
print(f"✅ Successful embeddings: {len(embeddings)}")
print(f"❌ Failed embeddings:     {failed}")
print(f"📐 Embedding shape:       {embeddings.shape}")
print(f"🔢 Numbers per face:      {embeddings.shape[1]}")
success_rate = (len(embeddings)/len(faces))*100
print(f"📈 Success rate:          {success_rate:.1f}%")
print("=" * 45)

# ─────────────────────────────────────────
# STEP 4 — Preview Embedding Chart
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Show first face image
face_img = cv2.imread(
    f"{cropped_folder}/{filenames[0]}"
)
face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
axes[0].imshow(face_rgb)
axes[0].set_title("Sample Face", fontsize=14)
axes[0].axis("off")

# Show embedding bar chart
axes[1].bar(range(len(embeddings[0])),
            embeddings[0],
            color='blue',
            alpha=0.6)
axes[1].set_title(
    f"Face Embedding ({len(embeddings[0])} Numbers)",
    fontsize=14
)
axes[1].set_xlabel("Embedding Dimension")
axes[1].set_ylabel("Value")
axes[1].axhline(y=0, color='red',
                linestyle='--', alpha=0.3)

plt.suptitle("Face Embedding Visualization", fontsize=16)
plt.tight_layout()
plt.show()
print("📌 Close popup window to finish!")