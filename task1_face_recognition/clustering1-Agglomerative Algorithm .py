import numpy as np
import pickle
import os
import shutil
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import matplotlib.pyplot as plt
from collections import Counter

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
embeddings_path = r"F:\internship docs\face detection and rec\embeddings.pkl"
cropped_folder  = r"F:\internship docs\face detection and rec\cropped_faces"
output_folder   = r"F:\internship docs\face detection and rec\clustered_faces"

# Clustering parameters
DISTANCE_THRESHOLD = 0.7  # Lower = stricter (fewer false positives, may split same person)
                          # Higher = looser (may group different people)
MIN_CLUSTER_SIZE = 1      # Minimum faces per cluster

# ─────────────────────────────────────────
# STEP 1 — Load Embeddings
# ─────────────────────────────────────────
print("=" * 50)
print("🔄 Loading embeddings...")
print("=" * 50)

with open(embeddings_path, "rb") as f:
    data = pickle.load(f)

embeddings = data["embeddings"]
filenames  = data["filenames"]

print(f"✅ Loaded {len(embeddings)} embeddings")
print(f"📐 Embedding dimension: {embeddings.shape[1]}")

# ─────────────────────────────────────────
# STEP 2 — Normalize Embeddings
# ─────────────────────────────────────────
# L2 normalization improves clustering accuracy
# After normalization, Euclidean distance ≈ cosine distance
embeddings_normalized = normalize(embeddings, norm='l2')
print("✅ Embeddings normalized (L2)")

# ─────────────────────────────────────────
# STEP 3 — Find Optimal Distance Threshold
# ─────────────────────────────────────────
print("\n" + "=" * 50)
print("🔍 Analyzing optimal clustering parameters...")
print("=" * 50)

# Compute linkage matrix for analysis
linkage_matrix = linkage(embeddings_normalized, method='average', metric='cosine')

# Test different thresholds to find best silhouette score
thresholds = np.arange(0.3, 1.2, 0.05)
best_threshold = DISTANCE_THRESHOLD
best_score = -1
best_n_clusters = 0

print("\nTesting distance thresholds:")
print("-" * 40)

for thresh in thresholds:
    labels = fcluster(linkage_matrix, t=thresh, criterion='distance')
    n_clusters = len(np.unique(labels))
    
    # Need at least 2 clusters for silhouette score
    if n_clusters >= 2 and n_clusters < len(embeddings):
        try:
            score = silhouette_score(embeddings_normalized, labels, metric='cosine')
            if score > best_score:
                best_score = score
                best_threshold = thresh
                best_n_clusters = n_clusters
        except:
            continue

print(f"✅ Best threshold: {best_threshold:.2f}")
print(f"✅ Best silhouette score: {best_score:.3f}")
print(f"✅ Number of clusters: {best_n_clusters}")

# ─────────────────────────────────────────
# STEP 4 — Perform Agglomerative Clustering
# ─────────────────────────────────────────
print("\n" + "=" * 50)
print("🧩 Performing Agglomerative Clustering...")
print("=" * 50)

# Method 1: Agglomerative Clustering with distance threshold
# This doesn't require knowing number of clusters beforehand
clustering = AgglomerativeClustering(
    n_clusters=None,
    distance_threshold=best_threshold,
    metric='cosine',
    linkage='average'
)

labels = clustering.fit_predict(embeddings_normalized)
n_clusters = len(np.unique(labels))

print(f"✅ Clustering complete!")
print(f"👥 Found {n_clusters} unique persons/groups")

# ─────────────────────────────────────────
# STEP 5 — Analyze Clusters
# ─────────────────────────────────────────
print("\n" + "=" * 50)
print("📊 CLUSTER ANALYSIS")
print("=" * 50)

cluster_counts = Counter(labels)
sorted_clusters = sorted(cluster_counts.items(), key=lambda x: x[1], reverse=True)

print(f"\n{'Cluster':<10} {'Faces':<10} {'Percentage':<12}")
print("-" * 32)

for cluster_id, count in sorted_clusters:
    percentage = (count / len(labels)) * 100
    print(f"Person {cluster_id:<4} {count:<10} {percentage:.1f}%")

# Statistics
cluster_sizes = list(cluster_counts.values())
print(f"\n📈 Statistics:")
print(f"   • Min faces per person: {min(cluster_sizes)}")
print(f"   • Max faces per person: {max(cluster_sizes)}")
print(f"   • Avg faces per person: {np.mean(cluster_sizes):.1f}")
print(f"   • Median faces per person: {np.median(cluster_sizes):.1f}")

# ─────────────────────────────────────────
# STEP 6 — Organize Faces into Folders
# ─────────────────────────────────────────
print("\n" + "=" * 50)
print("📁 Organizing faces into folders...")
print("=" * 50)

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
    # Create folder for this person
    person_folder = os.path.join(output_folder, f"person_{cluster_id:03d}")
    os.makedirs(person_folder, exist_ok=True)
    
    # Copy all faces of this person
    for filename in files:
        src = os.path.join(cropped_folder, filename)
        dst = os.path.join(person_folder, filename)
        if os.path.exists(src):
            shutil.copy2(src, dst)

print(f"✅ Faces organized into: {output_folder}")
print(f"✅ Created {n_clusters} person folders")

# ─────────────────────────────────────────
# STEP 7 — Save Clustering Results
# ─────────────────────────────────────────
results = {
    "labels": labels,
    "filenames": filenames,
    "n_clusters": n_clusters,
    "threshold": best_threshold,
    "cluster_to_files": cluster_to_files
}

results_path = r"F:\internship docs\face detection and rec\clustering_results.pkl"
with open(results_path, "wb") as f:
    pickle.dump(results, f)

print(f"✅ Results saved to: {results_path}")

# ─────────────────────────────────────────
# STEP 8 — Visualizations
# ─────────────────────────────────────────
print("\n" + "=" * 50)
print("📊 Creating visualizations...")
print("=" * 50)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Cluster size distribution
ax1 = axes[0, 0]
sizes = [cluster_counts[i] for i in range(n_clusters)]
ax1.bar(range(n_clusters), sizes, color='steelblue', alpha=0.7)
ax1.set_xlabel('Person ID', fontsize=12)
ax1.set_ylabel('Number of Faces', fontsize=12)
ax1.set_title('Faces per Person', fontsize=14)
ax1.axhline(y=np.mean(sizes), color='red', linestyle='--', label=f'Mean: {np.mean(sizes):.1f}')
ax1.legend()

# 2. Dendrogram (showing hierarchical relationships)
ax2 = axes[0, 1]
# Limit dendrogram for readability
max_display = min(50, len(embeddings))
dendrogram(
    linkage_matrix,
    truncate_mode='lastp',
    p=max_display,
    ax=ax2,
    leaf_rotation=90,
    leaf_font_size=8
)
ax2.set_title('Hierarchical Clustering Dendrogram', fontsize=14)
ax2.set_xlabel('Cluster Size', fontsize=12)
ax2.set_ylabel('Distance', fontsize=12)
ax2.axhline(y=best_threshold, color='red', linestyle='--', label=f'Threshold: {best_threshold:.2f}')
ax2.legend()

# 3. Cluster size histogram
ax3 = axes[1, 0]
ax3.hist(sizes, bins=min(20, n_clusters), color='green', alpha=0.7, edgecolor='black')
ax3.set_xlabel('Cluster Size (Faces per Person)', fontsize=12)
ax3.set_ylabel('Frequency', fontsize=12)
ax3.set_title('Distribution of Cluster Sizes', fontsize=14)

# 4. Pie chart of top clusters
ax4 = axes[1, 1]
top_n = min(10, n_clusters)
top_clusters = sorted_clusters[:top_n]
other_count = sum([c[1] for c in sorted_clusters[top_n:]])

pie_labels = [f"Person {c[0]}" for c in top_clusters]
pie_sizes = [c[1] for c in top_clusters]

if other_count > 0:
    pie_labels.append("Others")
    pie_sizes.append(other_count)

colors = plt.cm.tab20(np.linspace(0, 1, len(pie_sizes)))
ax4.pie(pie_sizes, labels=pie_labels, autopct='%1.1f%%', colors=colors, startangle=90)
ax4.set_title(f'Top {top_n} Persons by Face Count', fontsize=14)

plt.tight_layout()
plt.savefig(r"F:\internship docs\face detection and rec\clustering_analysis.png", dpi=150)
plt.show()

print("✅ Visualization saved to: clustering_analysis.png")

# ─────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────
print("\n" + "=" * 50)
print("🎉 CLUSTERING COMPLETE!")
print("=" * 50)
print(f"""
📊 Summary:
   • Total faces processed: {len(embeddings)}
   • Unique persons found:  {n_clusters}
   • Distance threshold:    {best_threshold:.2f}
   • Silhouette score:      {best_score:.3f}
   
📁 Output:
   • Clustered faces: {output_folder}
   • Results file:    {results_path}
   • Analysis chart:  clustering_analysis.png
   
💡 Tips for better accuracy:
   • Lower threshold (0.4-0.6) = stricter grouping (fewer false matches)
   • Higher threshold (0.8-1.0) = looser grouping (may merge similar people)
   • Current threshold {best_threshold:.2f} was auto-optimized
""")
