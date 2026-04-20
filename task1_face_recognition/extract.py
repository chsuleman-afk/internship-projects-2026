import cv2
import os
from tqdm import tqdm

def extract_frames(video_path, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("❌ Error: Could not open video!")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames // fps

    print(f"📹 Video FPS: {fps}")
    print(f"📹 Total Frames: {total_frames}")
    print(f"📹 Duration: {duration//60} minutes {duration%60} seconds")
    print(f"📹 Frames to extract: {duration}")
    print(f"⏳ Starting extraction...")

    frame_count = 0
    saved_count = 0
    pbar = tqdm(total=duration, desc="Extracting Frames")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % fps == 0:
            filename = f"{output_folder}/frame_{saved_count:04d}.jpg"
            cv2.imwrite(filename, frame)
            saved_count += 1
            pbar.update(1)
        frame_count += 1

    pbar.close()
    cap.release()
    print(f"\n✅ Done! Extracted {saved_count} frames!")
    print(f"📁 Frames saved in: {output_folder}")

# ─────────────────────────────────────────
# YOUR PATHS
# ─────────────────────────────────────────
video_path = r"F:\internship docs\clip_forFace.mp4"
output_folder = r"F:\internship docs\face detection and rec\frames_output"

extract_frames(video_path, output_folder)