import cv2
import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

frames_folder = r"F:\internship docs\face detection and rec\frames_output"
frames = sorted(os.listdir(frames_folder))

# ─────────────────────────────────────────
# Show Resolution Info
# ─────────────────────────────────────────
sample_img = cv2.imread(f"{frames_folder}/{frames[0]}")
height, width, channels = sample_img.shape

print("=" * 40)
print("📐 IMAGE RESOLUTION INFO")
print("=" * 40)
print(f"📏 Width:    {width} pixels")
print(f"📏 Height:   {height} pixels")
print(f"📦 Total Pixels: {width * height:,}")
print(f"✅ Total Frames: {len(frames)}")
print("=" * 40)

# ─────────────────────────────────────────
# Show 6 Sample Frames
# ─────────────────────────────────────────
sample = frames[::len(frames)//6][:6]

fig, axes = plt.subplots(2, 3, figsize=(8, 4))
axes = axes.flatten()

for i, frame_file in enumerate(sample):
    img = mpimg.imread(f"{frames_folder}/{frame_file}")
    axes[i].imshow(img)
    axes[i].set_title(frame_file)
    axes[i].axis("off")

plt.suptitle("✅ Sample Extracted Frames — VS Code", fontsize=16)
plt.tight_layout()
plt.savefig("sample_frames_preview.png")  # Save the plot as an image
plt.show()  # This may not work in VS Code terminal, but saving works

print("✅ Preview complete!")
print("📌 Note: Close the popup window to continue!")