import os
import json
import pickle
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
CLUSTERED_FOLDER = r"F:\internship docs\face detection and rec\clustered_faces_hdbscan"
EMBEDDINGS_PATH = r"F:\internship docs\face detection and rec\embeddings.pkl"
LABELS_OUTPUT = r"F:\internship docs\face detection and rec\person_labels.json"
LABELED_EMBEDDINGS_OUTPUT = r"F:\internship docs\face detection and rec\labeled_embeddings.pkl"

SAMPLES_TO_SHOW = 3  # Number of sample faces to display per group

# ─────────────────────────────────────────
# STEP 1 — Scan Clustered Folders
# ─────────────────────────────────────────
def get_person_folders(base_folder):
    """Get all person_XXX folders sorted by number."""
    folders = []
    for item in os.listdir(base_folder):
        item_path = os.path.join(base_folder, item)
        if os.path.isdir(item_path) and item.startswith("person_"):
            folders.append(item)
    
    # Sort by the number in person_XXX
    folders.sort(key=lambda x: int(x.split("_")[1]))
    return folders


def get_sample_images(folder_path, num_samples=3):
    """Get sample image paths from a folder."""
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    images = []
    
    for file in os.listdir(folder_path):
        ext = os.path.splitext(file)[1].lower()
        if ext in valid_extensions:
            images.append(os.path.join(folder_path, file))
    
    # Return up to num_samples images
    return images[:min(num_samples, len(images))]


def display_sample_faces(image_paths, group_name):
    """Display sample faces in a matplotlib window."""
    num_images = len(image_paths)
    if num_images == 0:
        print(f"  ⚠️ No images found in {group_name}")
        return
    
    fig, axes = plt.subplots(1, num_images, figsize=(4 * num_images, 4))
    
    # Handle single image case
    if num_images == 1:
        axes = [axes]
    
    for idx, (ax, img_path) in enumerate(zip(axes, image_paths)):
        img = cv2.imread(img_path)
        if img is not None:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
            ax.set_title(f"Sample {idx + 1}", fontsize=12)
        else:
            ax.text(0.5, 0.5, "Failed to load", ha='center', va='center')
        ax.axis("off")
    
    fig.suptitle(f"Group: {group_name}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.5)
    
    return fig


# ─────────────────────────────────────────
# STEP 2 — Label Each Group
# ─────────────────────────────────────────
def label_groups():
    """Interactive labeling of person groups."""
    print("\n" + "=" * 50)
    print("🏷️  FACE GROUP LABELING TOOL")
    print("=" * 50)
    
    # Check if clustered folder exists
    if not os.path.exists(CLUSTERED_FOLDER):
        print(f"❌ Error: Clustered folder not found: {CLUSTERED_FOLDER}")
        return None
    
    # Get all person folders
    person_folders = get_person_folders(CLUSTERED_FOLDER)
    total_groups = len(person_folders)
    
    if total_groups == 0:
        print("❌ No person_XXX folders found!")
        return None
    
    print(f"\n📁 Found {total_groups} person groups to label")
    print("💡 Type a name and press Enter, or just press Enter to skip")
    print("💡 Type 'quit' to stop labeling (progress will be saved)")
    print("-" * 50)
    
    # Load existing labels if any
    labels = {}
    if os.path.exists(LABELS_OUTPUT):
        try:
            with open(LABELS_OUTPUT, 'r', encoding='utf-8') as f:
                labels = json.load(f)
            print(f"📂 Loaded {len(labels)} existing labels")
        except Exception as e:
            print(f"⚠️ Could not load existing labels: {e}")
    
    labeled_count = 0
    skipped_count = 0
    
    for idx, folder_name in enumerate(person_folders, 1):
        folder_path = os.path.join(CLUSTERED_FOLDER, folder_name)
        
        # Check if already labeled
        if folder_name in labels and labels[folder_name]:
            print(f"\n[{idx}/{total_groups}] {folder_name} → Already labeled as: '{labels[folder_name]}'")
            relabel = input("  Re-label? (y/N): ").strip().lower()
            if relabel != 'y':
                labeled_count += 1
                continue
        
        # Get sample images
        sample_images = get_sample_images(folder_path, SAMPLES_TO_SHOW)
        num_faces = len([f for f in os.listdir(folder_path) 
                        if os.path.splitext(f)[1].lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}])
        
        print(f"\n[{idx}/{total_groups}] {folder_name} ({num_faces} faces)")
        
        # Display sample faces
        fig = None
        if sample_images:
            try:
                fig = display_sample_faces(sample_images, folder_name)
            except Exception as e:
                print(f"  ⚠️ Could not display images: {e}")
        
        # Get user input
        name = input("  Enter name (or press Enter to skip): ").strip()
        
        # Close the figure
        if fig:
            plt.close(fig)
        
        # Handle quit command
        if name.lower() == 'quit':
            print("\n⏹️ Stopping labeling...")
            break
        
        # Save the label
        if name:
            labels[folder_name] = name
            labeled_count += 1
            print(f"  ✅ Labeled as: '{name}'")
        else:
            labels[folder_name] = ""
            skipped_count += 1
            print(f"  ⏭️ Skipped")
        
        # Save progress after each label
        try:
            with open(LABELS_OUTPUT, 'w', encoding='utf-8') as f:
                json.dump(labels, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"  ⚠️ Could not save progress: {e}")
    
    plt.close('all')
    
    print("\n" + "-" * 50)
    print(f"✅ Labeled: {labeled_count}")
    print(f"⏭️ Skipped: {skipped_count}")
    print(f"💾 Labels saved to: {LABELS_OUTPUT}")
    
    return labels


# ─────────────────────────────────────────
# STEP 3 — Create Labeled Embeddings
# ─────────────────────────────────────────
def create_labeled_embeddings(labels):
    """Load embeddings and create averaged embeddings for each labeled person."""
    print("\n" + "=" * 50)
    print("🔢 CREATING LABELED EMBEDDINGS")
    print("=" * 50)
    
    # Load embeddings
    if not os.path.exists(EMBEDDINGS_PATH):
        print(f"❌ Error: Embeddings file not found: {EMBEDDINGS_PATH}")
        return None
    
    try:
        with open(EMBEDDINGS_PATH, 'rb') as f:
            data = pickle.load(f)
        
        embeddings = data['embeddings']
        filenames = data['filenames']
        print(f"📂 Loaded {len(embeddings)} embeddings")
    except Exception as e:
        print(f"❌ Error loading embeddings: {e}")
        return None
    
    # Create filename to embedding mapping
    filename_to_embedding = {}
    for fname, emb in zip(filenames, embeddings):
        filename_to_embedding[fname] = emb
    
    # Process each labeled person
    labeled_embeddings = {}
    
    for folder_name, person_name in labels.items():
        if not person_name:  # Skip unlabeled
            continue
        
        folder_path = os.path.join(CLUSTERED_FOLDER, folder_name)
        if not os.path.exists(folder_path):
            print(f"  ⚠️ Folder not found: {folder_name}")
            continue
        
        # Get all face files in this folder
        face_files = [f for f in os.listdir(folder_path) 
                     if os.path.splitext(f)[1].lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}]
        
        # Collect embeddings for this person
        person_embeddings = []
        matched_count = 0
        
        for face_file in face_files:
            # Try to find matching embedding
            if face_file in filename_to_embedding:
                person_embeddings.append(filename_to_embedding[face_file])
                matched_count += 1
        
        if person_embeddings:
            # Calculate average embedding
            avg_embedding = np.mean(person_embeddings, axis=0)
            
            # Normalize the embedding (L2 normalization)
            avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
            
            labeled_embeddings[person_name] = {
                'embedding': avg_embedding,
                'face_count': len(face_files),
                'matched_embeddings': matched_count,
                'source_folder': folder_name
            }
            
            print(f"  ✅ {person_name}: {matched_count}/{len(face_files)} faces → averaged embedding")
        else:
            print(f"  ⚠️ {person_name}: No matching embeddings found")
    
    # Save labeled embeddings
    if labeled_embeddings:
        try:
            with open(LABELED_EMBEDDINGS_OUTPUT, 'wb') as f:
                pickle.dump(labeled_embeddings, f)
            print(f"\n💾 Saved {len(labeled_embeddings)} labeled embeddings to:")
            print(f"   {LABELED_EMBEDDINGS_OUTPUT}")
        except Exception as e:
            print(f"❌ Error saving labeled embeddings: {e}")
    
    return labeled_embeddings


# ─────────────────────────────────────────
# STEP 4 — Print Summary
# ─────────────────────────────────────────
def print_summary(labels, labeled_embeddings):
    """Print final summary of all labeled persons."""
    print("\n" + "=" * 50)
    print("📊 LABELING SUMMARY")
    print("=" * 50)
    
    if not labels:
        print("No labels found.")
        return
    
    # Count statistics
    total_groups = len(labels)
    labeled_groups = sum(1 for v in labels.values() if v)
    skipped_groups = total_groups - labeled_groups
    
    print(f"\n📁 Total groups:    {total_groups}")
    print(f"✅ Labeled:         {labeled_groups}")
    print(f"⏭️ Skipped:         {skipped_groups}")
    
    # List all labeled persons
    if labeled_embeddings:
        print(f"\n🏷️  LABELED PERSONS ({len(labeled_embeddings)}):")
        print("-" * 40)
        
        for idx, (name, data) in enumerate(sorted(labeled_embeddings.items()), 1):
            face_count = data.get('face_count', 0)
            source = data.get('source_folder', 'unknown')
            print(f"  {idx:2d}. {name:20s} ({face_count} faces) ← {source}")
    
    print("\n" + "=" * 50)
    print("✅ LABELING COMPLETE!")
    print("=" * 50)
    print(f"\n📄 Files created:")
    print(f"   • {LABELS_OUTPUT}")
    if labeled_embeddings:
        print(f"   • {LABELED_EMBEDDINGS_OUTPUT}")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "🚀 " * 20)
    print("     FACE GROUP LABELING TOOL")
    print("🚀 " * 20)
    
    # Step 1: Interactive labeling
    labels = label_groups()
    
    if labels:
        # Step 2: Create labeled embeddings
        labeled_embeddings = create_labeled_embeddings(labels)
        
        # Step 3: Print summary
        print_summary(labels, labeled_embeddings)
    else:
        print("\n❌ No labels were created.")
    
    print("\n👋 Done!")
