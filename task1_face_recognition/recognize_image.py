"""
Face Recognition - Folder Batch Processing
Usage:
  python recognize_image.py "test images"     # Process folder of images
  python recognize_image.py                    # Default: "test images" folder

Outputs:
  output_images/          - Annotated images with bounding boxes
  recognition_report.csv  - Detailed CSV report of all detections
"""

import os
import sys
import json
import pickle
import numpy as np
import cv2
import pandas as pd
from datetime import datetime
from deepface import DeepFace
from pathlib import Path
from tqdm import tqdm

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
LABELED_EMBEDDINGS_PATH = r"F:\internship docs\face detection and rec\labeled_embeddings.pkl"
PERSON_LABELS_PATH = r"F:\internship docs\face detection and rec\person_labels.json"
DEFAULT_INPUT_FOLDER = r"F:\internship docs\face detection and rec\test images"
OUTPUT_FOLDER = r"F:\internship docs\face detection and rec\output_images"
SIMILARITY_THRESHOLD = 0.6
VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

# Colors for bounding boxes (BGR)
BOX_COLOR = (0, 255, 0)  # Green
TEXT_COLOR = (255, 255, 255)  # White
TEXT_BG_COLOR = (0, 255, 0)  # Green


def load_labeled_embeddings():
    """Load labeled embeddings from pickle file."""
    if not os.path.exists(LABELED_EMBEDDINGS_PATH):
        print(f"❌ Error: Labeled embeddings not found: {LABELED_EMBEDDINGS_PATH}")
        print("   Run label_groups.py first to create labeled embeddings.")
        sys.exit(1)
    
    with open(LABELED_EMBEDDINGS_PATH, 'rb') as f:
        data = pickle.load(f)
    
    return data


def cosine_similarity(embedding1, embedding2):
    """Calculate cosine similarity between two embeddings."""
    embedding1 = np.array(embedding1).flatten()
    embedding2 = np.array(embedding2).flatten()
    
    dot_product = np.dot(embedding1, embedding2)
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)


def identify_face(face_embedding, labeled_embeddings):
    """Find the best matching person for a face embedding.
    Returns: (best_name, confidence, second_best_name, second_best_confidence)
    """
    similarities = []
    
    for person_name, data in labeled_embeddings.items():
        stored_embedding = data['embedding']
        similarity = cosine_similarity(face_embedding, stored_embedding)
        similarities.append((person_name, similarity))
    
    # Sort by similarity descending
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    best_match = similarities[0][0] if similarities else None
    best_similarity = similarities[0][1] if similarities else -1
    
    # Second best match
    second_best_name = similarities[1][0] if len(similarities) > 1 else "N/A"
    second_best_score = similarities[1][1] * 100 if len(similarities) > 1 else 0.0
    
    # Check if above threshold
    if best_similarity >= SIMILARITY_THRESHOLD:
        confidence = best_similarity * 100
        return best_match, confidence, second_best_name, second_best_score
    else:
        return "Unknown", best_similarity * 100, second_best_name, second_best_score


def detect_and_recognize_faces(image_path, labeled_embeddings):
    """Detect faces in image and recognize them."""
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Error: Could not read image: {image_path}")
        return None, []
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = []
    
    print(f"🔍 Detecting faces in: {image_path}")
    
    try:
        # Detect faces using DeepFace
        faces = DeepFace.extract_faces(
            img_path=image_path,
            detector_backend='opencv',
            enforce_detection=False
        )
        
        print(f"👤 Found {len(faces)} face(s)")
        
        for idx, face_data in enumerate(faces):
            # Get face region
            facial_area = face_data.get('facial_area', {})
            x = facial_area.get('x', 0)
            y = facial_area.get('y', 0)
            w = facial_area.get('w', 0)
            h = facial_area.get('h', 0)
            
            # Skip if no valid face area
            if w == 0 or h == 0:
                continue
            
            # Get embedding for this face
            try:
                embedding_result = DeepFace.represent(
                    img_path=image_path,
                    model_name="Facenet",
                    enforce_detection=False,
                    detector_backend='opencv'
                )
                
                if embedding_result and idx < len(embedding_result):
                    face_embedding = embedding_result[idx]['embedding']
                elif embedding_result:
                    face_embedding = embedding_result[0]['embedding']
                else:
                    continue
                
                # Identify the face
                person_name, confidence, second_best_name, second_best_score = identify_face(face_embedding, labeled_embeddings)
                
                results.append({
                    'name': person_name,
                    'confidence': confidence,
                    'bbox': (x, y, w, h),
                    'second_best_name': second_best_name,
                    'second_best_score': second_best_score
                })
                
                # Draw bounding box
                cv2.rectangle(img, (x, y), (x + w, y + h), BOX_COLOR, 2)
                
                # Prepare label text
                if person_name != "Unknown":
                    label = f"{person_name} ({confidence:.0f}%)"
                else:
                    label = f"Unknown ({confidence:.0f}%)"
                
                # Calculate text size
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 2
                (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
                
                # Draw text background
                cv2.rectangle(img, (x, y - text_h - 10), (x + text_w + 10, y), TEXT_BG_COLOR, -1)
                
                # Draw text
                cv2.putText(img, label, (x + 5, y - 5), font, font_scale, TEXT_COLOR, thickness)
                
                # Print detection
                print(f"   Detected: {person_name} (confidence: {confidence:.0f}%)")
                
            except Exception as e:
                print(f"   ⚠️ Could not process face {idx + 1}: {e}")
                continue
    
    except Exception as e:
        print(f"❌ Face detection failed: {e}")
        return img, results
    
    return img, results


def generate_csv_report(all_rows, total_images, total_faces, total_recognized, total_unknown, output_csv_path):
    """Generate a single CSV report for all processed images with a summary row."""
    df = pd.DataFrame(all_rows)

    # Add summary row
    summary_row = {
        'Sr_No': '',
        'Image_Name': '--- SUMMARY ---',
        'Face_Number': '',
        'Detected_Person': '',
        'Confidence_Score': '',
        'Match_Status': '',
        'Threshold_Used': '',
        'Model_Used': '',
        'Timestamp': f"Total_Images_Tested: {total_images} | "
                     f"Total_Faces_Detected: {total_faces} | "
                     f"Total_Recognized: {total_recognized} | "
                     f"Total_Unknown: {total_unknown}"
    }
    df = pd.concat([df, pd.DataFrame([summary_row])], ignore_index=True)

    df.to_csv(output_csv_path, index=False)
    print(f"\n📄 CSV report saved: {output_csv_path}")
    return df


def process_single_image(image_path, labeled_embeddings, output_folder):
    """Process a single image: detect, recognize, save annotated output."""
    annotated_img, results = detect_and_recognize_faces(image_path, labeled_embeddings)

    if annotated_img is None:
        return None, []

    # Save annotated image to output folder
    os.makedirs(output_folder, exist_ok=True)
    input_path = Path(image_path)
    output_path = Path(output_folder) / f"output_{input_path.name}"
    cv2.imwrite(str(output_path), annotated_img)

    return output_path, results


def process_folder(folder_path, labeled_embeddings):
    """Process all images in a folder, generate one unified CSV report."""
    # Get all image files
    image_files = []
    for file in sorted(os.listdir(folder_path)):
        ext = os.path.splitext(file)[1].lower()
        if ext in VALID_EXTENSIONS:
            image_files.append(os.path.join(folder_path, file))

    if not image_files:
        print(f"❌ No images found in: {folder_path}")
        return

    print(f"\n📁 Found {len(image_files)} image(s) to process")

    # Create output folder for annotated images
    output_folder = os.path.join(folder_path, "output_images")
    os.makedirs(output_folder, exist_ok=True)
    print(f"📁 Output images folder: {output_folder}")

    # Collect all CSV rows across images
    all_csv_rows = []
    serial_no = 0
    total_recognized = 0
    total_unknown = 0
    person_counts = {}
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print()
    for image_path in tqdm(image_files, desc="Processing images"):
        filename = os.path.basename(image_path)

        output_path, results = process_single_image(image_path, labeled_embeddings, output_folder)

        if results:
            for face_idx, r in enumerate(results, start=1):
                serial_no += 1
                match_status = "Recognized" if r['name'] != "Unknown" else "Unknown"

                all_csv_rows.append({
                    'Sr_No': serial_no,
                    'Image_Name': filename,
                    'Face_Number': face_idx,
                    'Detected_Person': r['name'],
                    'Confidence_Score': f"{r['confidence']:.1f}%",
                    'Match_Status': match_status,
                    'Threshold_Used': SIMILARITY_THRESHOLD,
                    'Model_Used': 'FaceNet',
                    'Timestamp': timestamp
                })

                if r['name'] != "Unknown":
                    total_recognized += 1
                    person_counts[r['name']] = person_counts.get(r['name'], 0) + 1
                else:
                    total_unknown += 1

    total_faces = total_recognized + total_unknown
    total_images = len(image_files)

    # Generate unified CSV report
    csv_path = os.path.join(folder_path, "recognition_report.csv")
    generate_csv_report(all_csv_rows, total_images, total_faces,
                        total_recognized, total_unknown, csv_path)

    # Print terminal summary
    print("\n" + "=" * 50)
    print("📊 RECOGNITION SUMMARY")
    print("=" * 50)
    print(f"   Total Images Tested:   {total_images}")
    print(f"   Total Faces Detected:  {total_faces}")
    print(f"   Total Recognized:      {total_recognized}")
    print(f"   Total Unknown:         {total_unknown}")

    if person_counts:
        print("\n   Person detection counts:")
        sorted_persons = sorted(person_counts.items(), key=lambda x: x[1], reverse=True)
        for person_name, count in sorted_persons:
            print(f"   • {person_name}: {count} time(s)")

    print(f"\n   Output images saved to: {output_folder}")
    print(f"   CSV report saved to:    {csv_path}")


def main():
    print("\n" + "=" * 50)
    print("🎯 FACE RECOGNITION - BATCH PROCESSING")
    print("=" * 50)

    # Load labeled embeddings
    print("\n📂 Loading labeled embeddings...")
    labeled_embeddings = load_labeled_embeddings()
    print(f"   Loaded {len(labeled_embeddings)} known persons")

    # Determine input folder
    if len(sys.argv) >= 2:
        input_path = sys.argv[1]
    else:
        input_path = DEFAULT_INPUT_FOLDER
        print(f"\n📁 Using default folder: {input_path}")

    # Validate path
    if not os.path.exists(input_path):
        print(f"❌ Error: Path not found: {input_path}")
        sys.exit(1)

    if not os.path.isdir(input_path):
        print(f"❌ Error: Expected a folder, got a file: {input_path}")
        print("   Usage: python recognize_image.py <folder_path>")
        sys.exit(1)

    # Process entire folder
    process_folder(input_path, labeled_embeddings)

    print("\n✅ Done!")


if __name__ == "__main__":
    main()
