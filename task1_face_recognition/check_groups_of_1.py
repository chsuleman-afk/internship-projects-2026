import cv2
import os
import matplotlib
matplotlib.use('TkAgg')  # ← Add this line
import matplotlib.pyplot as plt
plt.close('all')  # ← Add this line too

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
# Change between these two:
USE_HDBSCAN = True  # Set to False for Agglomerative

if USE_HDBSCAN:
    clustered_folder = r"F:\internship docs\face detection and rec\clustered_faces_hdbscan"
else:
    clustered_folder = r"F:\internship docs\face detection and rec\clustered_faces"
# Change this to check any person
check_person = 12  

# ─────────────────────────────────────────
# Load person folder
# ─────────────────────────────────────────
person_folder = os.path.join(
    clustered_folder,
    f"person_{check_person:03d}"
)

if not os.path.exists(person_folder):
    print(f"❌ Person {check_person} folder not found!")
    print(f"Available persons: 0 to {len(os.listdir(clustered_folder))-1}")
    exit()

faces = sorted(os.listdir(person_folder))
print(f"👤 Person {check_person} has {len(faces)} faces")
print(f"👀 Check if all faces are same person!")

# ─────────────────────────────────────────
# Display all faces
# ─────────────────────────────────────────
cols = 5
rows = (len(faces) + cols - 1) // cols

fig, axes = plt.subplots(
    rows, cols,
    figsize=(20, rows * 4)
)
fig.patch.set_facecolor('#1a1a2e')
axes = axes.flatten()

for i, face_file in enumerate(faces):
    img_path = os.path.join(person_folder, face_file)
    img      = cv2.imread(img_path)
    img_rgb  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    axes[i].imshow(img_rgb)
    axes[i].set_title(
        f"Face {i+1}",
        fontsize=8,
        color='white'
    )
    axes[i].set_facecolor('#2a2a3e')
    axes[i].axis("off")

# Hide empty slots
for idx in range(len(faces), len(axes)):
    axes[idx].set_visible(False)

fig.patch.set_facecolor('#1a1a2e')
plt.suptitle(
    f"Person {check_person} — "
    f"{len(faces)} faces — "
    f"Are they same person?",
    fontsize=16,
    fontweight='bold',
    color='white'
)
plt.tight_layout()
plt.show()

print(f"✅ Person {check_person} preview complete!")
print(f"💡 Change check_person number to see next person!")