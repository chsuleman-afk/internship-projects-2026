import numpy as np
import pickle
import os
import shutil
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
embeddings_path = r"F:\internship docs\face detection and rec\embeddings.pkl"
clustered_folder = r"F:\internship docs\face detection and rec\clustered_faces_hdbscan"
noise_folder = os.path.join(clustered_folder, "noise_unassigned")

# Outlier detection thresholds
SIMILARITY_THRESHOLD = 0.7   # Faces below this avg similarity are outliers (raised from 0.5)
MIN_FACES_FOR_CHECK = 3      # Only check clusters with at least this many faces
USE_MEDIAN = True            # Use median instead of mean (more robust to outliers)
SHOW_ALL_STATS = True        # Show similarity stats for all clusters

# ─────────────────────────────────────────
# STEP 1 — Load Embeddings
# ─────────────────────────────────────────
print("=" * 60)
print("LOADING EMBEDDINGS")
print("=" * 60)

with open(embeddings_path, "rb") as f:
    data = pickle.load(f)

embeddings = data["embeddings"]
filenames = data["filenames"]

# Normalize embeddings for cosine similarity
embeddings_normalized = normalize(embeddings, norm='l2')

# Create filename -> embedding mapping
filename_to_embedding = {}
for fname, emb in zip(filenames, embeddings_normalized):
    filename_to_embedding[fname] = emb

print(f"Loaded {len(embeddings)} embeddings")

# ─────────────────────────────────────────
# STEP 2 — Ensure noise folder exists
# ─────────────────────────────────────────
os.makedirs(noise_folder, exist_ok=True)

# ─────────────────────────────────────────
# STEP 3 — Process each person folder
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("DETECTING OUTLIERS IN EACH CLUSTER")
print("=" * 60)

# Get all person folders
person_folders = sorted([
    f for f in os.listdir(clustered_folder)
    if f.startswith("person_") and os.path.isdir(os.path.join(clustered_folder, f))
])

total_outliers = 0
outlier_report = []
cluster_stats = []

for person_folder_name in person_folders:
    person_path = os.path.join(clustered_folder, person_folder_name)
    face_files = sorted([f for f in os.listdir(person_path) if f.endswith(('.jpg', '.png', '.jpeg'))])
    
    # Skip small clusters
    if len(face_files) < MIN_FACES_FOR_CHECK:
        continue
    
    # Get embeddings for this cluster
    cluster_embeddings = []
    valid_files = []
    
    for face_file in face_files:
        if face_file in filename_to_embedding:
            cluster_embeddings.append(filename_to_embedding[face_file])
            valid_files.append(face_file)
    
    if len(cluster_embeddings) < MIN_FACES_FOR_CHECK:
        continue
    
    cluster_embeddings = np.array(cluster_embeddings)
    
    # Calculate pairwise similarity matrix
    similarity_matrix = cosine_similarity(cluster_embeddings)
    
    # For each face, calculate average similarity to all other faces
    n_faces = len(cluster_embeddings)
    face_scores = []
    
    for i in range(n_faces):
        # Get similarities to all other faces (exclude self)
        other_similarities = np.concatenate([similarity_matrix[i, :i], similarity_matrix[i, i+1:]])
        
        if USE_MEDIAN:
            avg_sim = np.median(other_similarities)
        else:
            avg_sim = np.mean(other_similarities)
        
        face_scores.append((valid_files[i], avg_sim))
    
    # Sort by similarity (lowest first = most likely outliers)
    face_scores.sort(key=lambda x: x[1])
    
    # Calculate cluster's overall similarity
    all_similarities = similarity_matrix[np.triu_indices(n_faces, k=1)]
    cluster_median = np.median(all_similarities)
    cluster_min = np.min(all_similarities)
    cluster_max = np.max(all_similarities)
    lowest_face_sim = face_scores[0][1] if face_scores else 0
    
    # Store cluster stats
    cluster_stats.append({
        'name': person_folder_name,
        'faces': n_faces,
        'median': cluster_median,
        'min': cluster_min,
        'max': cluster_max,
        'lowest_face': lowest_face_sim,
        'lowest_file': face_scores[0][0] if face_scores else ''
    })
    
    # Adaptive threshold: faces significantly below cluster median
    adaptive_threshold = SIMILARITY_THRESHOLD
    
    # Find outliers
    outliers = []
    for face_file, score in face_scores:
        if score < adaptive_threshold:
            outliers.append((face_file, score))
    
    # Move outliers to noise folder
    if outliers:
        print(f"\n{person_folder_name}: Found {len(outliers)} outlier(s) out of {len(valid_files)} faces")
        print(f"  Cluster median similarity: {cluster_median:.3f}")
        print(f"  Threshold used: {adaptive_threshold:.3f}")
        
        for face_file, score in outliers:
            src = os.path.join(person_path, face_file)
            dst = os.path.join(noise_folder, face_file)
            
            # Handle duplicate filenames in noise folder
            if os.path.exists(dst):
                base, ext = os.path.splitext(face_file)
                counter = 1
                while os.path.exists(dst):
                    dst = os.path.join(noise_folder, f"{base}_{counter}{ext}")
                    counter += 1
            
            shutil.move(src, dst)
            print(f"    Moved: {face_file} (similarity: {score:.3f})")
            
            outlier_report.append({
                'person': person_folder_name,
                'file': face_file,
                'similarity': score,
                'cluster_median': cluster_median
            })
        
        total_outliers += len(outliers)

# ─────────────────────────────────────────
# STEP 4 — Summary Report
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("OUTLIER REMOVAL COMPLETE")
print("=" * 60)

# Show cluster similarity stats first
if SHOW_ALL_STATS and cluster_stats:
    print("\n" + "-" * 80)
    print("CLUSTER SIMILARITY STATISTICS")
    print("-" * 80)
    print(f"{'Cluster':<15} {'Faces':<7} {'Median':<8} {'Min':<8} {'Max':<8} {'Lowest Face':<12} {'File':<25}")
    print("-" * 80)
    
    for stat in cluster_stats:
        print(f"{stat['name']:<15} {stat['faces']:<7} {stat['median']:.3f}{'':<3} {stat['min']:.3f}{'':<3} {stat['max']:.3f}{'':<3} {stat['lowest_face']:.3f}{'':<7} {stat['lowest_file'][:24]:<25}")

print(f"\nTotal outliers removed: {total_outliers}")
print(f"Outliers moved to: {noise_folder}")

if outlier_report:
    print("\n" + "-" * 60)
    print("DETAILED REPORT")
    print("-" * 60)
    print(f"{'Person':<15} {'File':<35} {'Similarity':<12} {'Cluster Med':<12}")
    print("-" * 60)
    
    for entry in outlier_report:
        print(f"{entry['person']:<15} {entry['file']:<35} {entry['similarity']:.3f}{'':<7} {entry['cluster_median']:.3f}")

# ─────────────────────────────────────────
# STEP 5 — Show updated cluster sizes
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("UPDATED CLUSTER SIZES")
print("=" * 60)

print(f"\n{'Cluster':<15} {'Faces':<10}")
print("-" * 25)

for person_folder_name in person_folders:
    person_path = os.path.join(clustered_folder, person_folder_name)
    if os.path.exists(person_path):
        face_count = len([f for f in os.listdir(person_path) if f.endswith(('.jpg', '.png', '.jpeg'))])
        if face_count > 0:
            print(f"{person_folder_name:<15} {face_count:<10}")

# Count noise folder
if os.path.exists(noise_folder):
    noise_count = len([f for f in os.listdir(noise_folder) if f.endswith(('.jpg', '.png', '.jpeg'))])
    print(f"{'noise_unassigned':<15} {noise_count:<10}")

print("\nDone!")
