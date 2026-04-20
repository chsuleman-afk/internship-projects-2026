import numpy as np
import pickle
import os
import shutil
import hdbscan
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from collections import Counter

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
embeddings_path = r"F:\internship docs\face detection and rec\embeddings.pkl"
cropped_folder  = r"F:\internship docs\face detection and rec\cropped_faces"
output_folder   = r"F:\internship docs\face detection and rec\clustered_faces_hdbscan"

# HDBSCAN Parameters (optimized for face clustering)
# min_cluster_size: minimum faces to form a cluster (avoid splitting same person)
# min_samples: how conservative clustering is (higher = fewer clusters, more robust)
# cluster_selection_epsilon: merge clusters within this distance
MIN_CLUSTER_SIZE = 4        # At least 3 faces to form a valid cluster
MIN_SAMPLES = 1              # Core point requirement (lower = more clusters)
CLUSTER_SELECTION_EPSILON = 0.0  # 0 = no epsilon-based merging
CLUSTER_SELECTION_METHOD = 'leaf'  # 'leaf' for fine-grained, 'eom' for larger clusters


# ─────────────────────────────────────────
# STEP 1 — Load Embeddings
# ─────────────────────────────────────────
print("=" * 60)
print("LOADING EMBEDDINGS")
print("=" * 60)

with open(embeddings_path, "rb") as f:
    data = pickle.load(f)

embeddings = data["embeddings"]
filenames  = data["filenames"]

print(f"Loaded {len(embeddings)} embeddings")
print(f"Embedding dimension: {embeddings.shape[1]}")

# ─────────────────────────────────────────
# STEP 2 — Normalize Embeddings
# ─────────────────────────────────────────
# L2 normalization: makes Euclidean distance equivalent to cosine similarity
embeddings_normalized = normalize(embeddings, norm='l2')
print("Embeddings normalized (L2)")

# ─────────────────────────────────────────
# STEP 3 — HDBSCAN Parameter Optimization
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("OPTIMIZING HDBSCAN PARAMETERS")
print("=" * 60)

# Test different parameter combinations
best_params = {
    'min_cluster_size': MIN_CLUSTER_SIZE,
    'min_samples': MIN_SAMPLES,
    'cluster_selection_method': CLUSTER_SELECTION_METHOD
}
best_score = -1
best_labels = None
best_n_clusters = 0
best_noise_ratio = 1.0

# Parameter grid for optimization
min_cluster_sizes = [2, 3, 4, 5]
min_samples_list = [1, 2, 3]
methods = ['leaf', 'eom']

print("\nTesting parameter combinations...")
print("-" * 60)
print(f"{'min_cluster_size':<18} {'min_samples':<12} {'method':<8} {'clusters':<10} {'noise%':<8} {'score':<8}")
print("-" * 60)

for mcs in min_cluster_sizes:
    for ms in min_samples_list:
        for method in methods:
            try:
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=mcs,
                    min_samples=ms,
                    metric='euclidean',  # euclidean on L2-normalized = cosine
                    cluster_selection_method=method,
                    cluster_selection_epsilon=CLUSTER_SELECTION_EPSILON,
                    core_dist_n_jobs=-1  # Use all CPU cores
                )
                labels = clusterer.fit_predict(embeddings_normalized)
                
                # Count valid clusters (exclude noise = -1)
                unique_labels = set(labels)
                n_clusters = len([l for l in unique_labels if l >= 0])
                n_noise = np.sum(labels == -1)
                noise_ratio = n_noise / len(labels)
                
                # Calculate silhouette score (only if we have valid clusters)
                if n_clusters >= 2:
                    # Only include non-noise points for silhouette
                    mask = labels >= 0
                    if np.sum(mask) > n_clusters:
                        score = silhouette_score(
                            embeddings_normalized[mask], 
                            labels[mask], 
                            metric='euclidean'
                        )
                    else:
                        score = -1
                else:
                    score = -1
                
                print(f"{mcs:<18} {ms:<12} {method:<8} {n_clusters:<10} {noise_ratio*100:.1f}%{'':<4} {score:.3f}")
                
                # Select best: balance silhouette score with reasonable noise ratio
                # Prefer lower noise if scores are similar
                adjusted_score = score - (noise_ratio * 0.3)  # Penalize high noise
                
                if adjusted_score > best_score and n_clusters >= 2:
                    best_score = adjusted_score
                    best_params = {
                        'min_cluster_size': mcs,
                        'min_samples': ms,
                        'cluster_selection_method': method
                    }
                    best_labels = labels.copy()
                    best_n_clusters = n_clusters
                    best_noise_ratio = noise_ratio
                    
            except Exception as e:
                continue

print("-" * 60)
print(f"\nBest parameters:")
print(f"  min_cluster_size: {best_params['min_cluster_size']}")
print(f"  min_samples: {best_params['min_samples']}")
print(f"  cluster_selection_method: {best_params['cluster_selection_method']}")
print(f"  Clusters found: {best_n_clusters}")
print(f"  Noise ratio: {best_noise_ratio*100:.1f}%")

# ─────────────────────────────────────────
# STEP 4 — Final Clustering with Best Parameters
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("PERFORMING FINAL HDBSCAN CLUSTERING")
print("=" * 60)

final_clusterer = hdbscan.HDBSCAN(
    min_cluster_size=best_params['min_cluster_size'],
    min_samples=best_params['min_samples'],
    metric='euclidean',
    cluster_selection_method=best_params['cluster_selection_method'],
    cluster_selection_epsilon=CLUSTER_SELECTION_EPSILON,
    core_dist_n_jobs=-1,
    prediction_data=True  # Enable soft clustering/membership probabilities
)

labels = final_clusterer.fit_predict(embeddings_normalized)
probabilities = final_clusterer.probabilities_

# Get cluster stats
unique_labels = set(labels)
n_clusters = len([l for l in unique_labels if l >= 0])
n_noise = np.sum(labels == -1)

print(f"Clustering complete!")
print(f"Found {n_clusters} unique persons/clusters")
print(f"Noise points (unassigned faces): {n_noise} ({n_noise/len(labels)*100:.1f}%)")

# ─────────────────────────────────────────
# STEP 5 — Handle Noise Points (Optional Assignment)
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("HANDLING NOISE POINTS")
print("=" * 60)

# Option: Assign noise points to nearest cluster using approximate_predict
# This uses soft clustering to find the best cluster for orphan faces
if n_noise > 0:
    print(f"Attempting to assign {n_noise} noise points to nearest clusters...")
    
    noise_indices = np.where(labels == -1)[0]
    noise_embeddings = embeddings_normalized[noise_indices]
    
    # Use HDBSCAN's approximate_predict for soft assignment
    try:
        soft_labels, strengths = hdbscan.approximate_predict(final_clusterer, noise_embeddings)
        
        # Only assign if strength is above threshold
        ASSIGNMENT_THRESHOLD = 0.1
        assigned_count = 0
        
        for i, (idx, new_label, strength) in enumerate(zip(noise_indices, soft_labels, strengths)):
            if new_label >= 0 and strength > ASSIGNMENT_THRESHOLD:
                labels[idx] = new_label
                probabilities[idx] = strength
                assigned_count += 1
        
        print(f"Assigned {assigned_count} noise points to existing clusters")
        print(f"Remaining noise: {np.sum(labels == -1)}")
    except Exception as e:
        print(f"Could not assign noise points: {e}")

# Final counts
final_noise = np.sum(labels == -1)
final_clusters = len([l for l in set(labels) if l >= 0])

# ─────────────────────────────────────────
# STEP 6 — Analyze Clusters
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("CLUSTER ANALYSIS")
print("=" * 60)

# Only count valid clusters (not noise)
valid_mask = labels >= 0
cluster_counts = Counter(labels[valid_mask])
sorted_clusters = sorted(cluster_counts.items(), key=lambda x: x[1], reverse=True)

print(f"\n{'Cluster':<12} {'Faces':<10} {'Percentage':<12} {'Avg Confidence':<15}")
print("-" * 50)

for cluster_id, count in sorted_clusters:
    percentage = (count / len(labels)) * 100
    cluster_mask = labels == cluster_id
    avg_prob = np.mean(probabilities[cluster_mask])
    print(f"Person {cluster_id:<5} {count:<10} {percentage:.1f}%{'':<6} {avg_prob:.3f}")

# Noise report
if final_noise > 0:
    print(f"\n{'NOISE':<12} {final_noise:<10} {final_noise/len(labels)*100:.1f}%")

# Statistics
if len(cluster_counts) > 0:
    cluster_sizes = list(cluster_counts.values())
    print(f"\nStatistics (valid clusters only):")
    print(f"   Min faces per person: {min(cluster_sizes)}")
    print(f"   Max faces per person: {max(cluster_sizes)}")
    print(f"   Avg faces per person: {np.mean(cluster_sizes):.1f}")
    print(f"   Median faces per person: {np.median(cluster_sizes):.1f}")

# ─────────────────────────────────────────
# STEP 7 — Organize Faces into Folders
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("ORGANIZING FACES INTO FOLDERS")
print("=" * 60)

# Create output directory
if os.path.exists(output_folder):
    shutil.rmtree(output_folder)
os.makedirs(output_folder)

# Create mapping of cluster to filenames
cluster_to_files = {}
for filename, label in zip(filenames, labels):
    if label not in cluster_to_files:
        cluster_to_files[label] = []
    cluster_to_files[label].append(filename)

# Copy files to respective cluster folders
for cluster_id, files in cluster_to_files.items():
    if cluster_id == -1:
        # Noise points go to special folder
        person_folder = os.path.join(output_folder, "noise_unassigned")
    else:
        person_folder = os.path.join(output_folder, f"person_{cluster_id:03d}")
    
    os.makedirs(person_folder, exist_ok=True)
    
    for filename in files:
        src = os.path.join(cropped_folder, filename)
        dst = os.path.join(person_folder, filename)
        if os.path.exists(src):
            shutil.copy2(src, dst)

print(f"Faces organized into: {output_folder}")
print(f"Created {final_clusters} person folders")
if final_noise > 0:
    print(f"Noise faces placed in: noise_unassigned/")

# ─────────────────────────────────────────
# STEP 8 — Save Clustering Results
# ─────────────────────────────────────────
results = {
    "labels": labels,
    "filenames": filenames,
    "probabilities": probabilities,
    "n_clusters": final_clusters,
    "n_noise": final_noise,
    "parameters": best_params,
    "cluster_to_files": cluster_to_files
}

results_path = r"F:\internship docs\face detection and rec\clustering_results.pkl"
with open(results_path, "wb") as f:
    pickle.dump(results, f)

print(f"Results saved to: {results_path}")

# ─────────────────────────────────────────
# STEP 9 — Visualizations
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("CREATING VISUALIZATIONS")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Get sizes list early for all plots
sizes = [c[1] for c in sorted_clusters] if sorted_clusters else []

# 1. Cluster size distribution (bar chart)
ax1 = axes[0, 0]
if len(sizes) > 0:
    ax1.bar(range(len(sizes)), sizes, color='steelblue', alpha=0.7)
    ax1.set_xlabel('Person ID', fontsize=12)
    ax1.set_ylabel('Number of Faces', fontsize=12)
    ax1.set_title(f'Faces per Person ({final_clusters} clusters)', fontsize=14)
    mean_size = float(np.mean(sizes))
    ax1.axhline(y=mean_size, color='red', linestyle='--', label=f'Mean: {mean_size:.1f}')
    ax1.legend()
else:
    ax1.text(0.5, 0.5, 'No clusters', ha='center', va='center')

# 2. Membership probability distribution
ax2 = axes[0, 1]
valid_probs = probabilities[labels >= 0]
if len(valid_probs) > 0:
    ax2.hist(valid_probs, bins=30, color='green', alpha=0.7, edgecolor='black')
    ax2.set_xlabel('Cluster Membership Probability', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Cluster Membership Confidence', fontsize=14)
    ax2.axvline(x=float(np.mean(valid_probs)), color='red', linestyle='--', 
                label=f'Mean: {float(np.mean(valid_probs)):.3f}')
    ax2.legend()
else:
    ax2.text(0.5, 0.5, 'No data', ha='center', va='center')

# 3. Cluster size histogram
ax3 = axes[1, 0]
if len(sizes) > 0:
    n_bins = min(20, len(sizes))
    ax3.hist(sizes, bins=n_bins, color='orange', alpha=0.7, edgecolor='black')
    ax3.set_xlabel('Cluster Size (Faces per Person)', fontsize=12)
    ax3.set_ylabel('Number of Clusters', fontsize=12)
    ax3.set_title('Distribution of Cluster Sizes', fontsize=14)
else:
    ax3.text(0.5, 0.5, 'No clusters', ha='center', va='center')

# 4. Pie chart of top clusters (simplified)
ax4 = axes[1, 1]
if len(sorted_clusters) > 0:
    top_n = min(10, len(sorted_clusters))
    top_clusters = sorted_clusters[:top_n]
    other_count = sum([c[1] for c in sorted_clusters[top_n:]])
    
    pie_labels = [f"P{c[0]}" for c in top_clusters]
    pie_sizes = [int(c[1]) for c in top_clusters]
    
    if other_count > 0:
        pie_labels.append("Others")
        pie_sizes.append(int(other_count))
    
    if final_noise > 0:
        pie_labels.append("Noise")
        pie_sizes.append(int(final_noise))
    
    ax4.pie(pie_sizes, labels=pie_labels, autopct='%1.1f%%', startangle=90)
    ax4.set_title(f'Face Distribution (Top {top_n} + Noise)', fontsize=14)
else:
    ax4.text(0.5, 0.5, 'No clusters found', ha='center', va='center')
    ax4.set_title('Cluster Distribution', fontsize=14)

plt.tight_layout()
plt.savefig(r"F:\internship docs\face detection and rec\clustering_analysis_hdbscan.png", dpi=150)
print("Visualization saved to: clustering_analysis_hdbscan.png")

# Show plot (non-blocking)
try:
    plt.show(block=False)
    plt.pause(0.1)
except:
    pass

# ─────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("HDBSCAN CLUSTERING COMPLETE!")
print("=" * 60)
print(f"""
Summary:
   Total faces processed: {len(embeddings)}
   Unique persons found:  {final_clusters}
   Noise (unassigned):    {final_noise} ({final_noise/len(labels)*100:.1f}%)
   
Parameters used:
   min_cluster_size: {best_params['min_cluster_size']}
   min_samples: {best_params['min_samples']}
   cluster_selection: {best_params['cluster_selection_method']}
   
Output:
   Clustered faces: {output_folder}
   Results file:    {results_path}
   Analysis chart:  clustering_analysis_hdbscan.png
   
HDBSCAN Advantages:
   - Automatically determines number of clusters
   - Identifies noise/outliers (unrecognizable faces)
   - Handles clusters of varying densities
   - Provides membership probabilities for each face
""")
