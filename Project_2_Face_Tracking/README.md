
# 🎯 Face Detection & Person Tracking Pipeline

Automatically detects, tracks, and generates screen-time reports for every person who appears in video clips.

**Give it MP4 videos → Get CSV reports showing who appeared, when, and for how long.**

---

## 📊 Proven Results

| Metric | Value |
|--------|-------|
| Videos processed | 48 clips (24 hours of footage) |
| Face embeddings generated | 34,345 |
| Unique persons identified | 299 |
| Noise rate | 15.1% ✅ (industry standard: <20% = good) |
| Timestamp accuracy | ±1 second |

---

## 🔄 Pipeline Overview

```
MP4 Videos
    ↓
Extract 1 frame/second
    ↓
MediaPipe BlazeFace → Detect & crop faces
    ↓
pHash → Remove duplicate faces
    ↓
ArcFace → Convert faces to 512D fingerprints
    ↓
HDBSCAN → Group similar fingerprints into persons
    ↓
Centroid Merge → Fix fragmented groups
    ↓
Manual Naming → You name each group via widget
    ↓
CSV Reports → Who appeared, when, how long
```

---

## 📁 Repository Contents

```
face_pipeline_clean.ipynb   ← Main notebook (run this!)
README.md                   ← This file
```

---

## ⚡ Quick Start

### Requirements
- Google Colab account (free tier works)
- GPU runtime: **Tesla T4** (Runtime → Change runtime type → GPU)
- Your MP4 video clips uploaded to Google Drive
- Google Drive service account credentials (for automated download)

### Steps

**1. Open in Colab**
- Upload `face_pipeline_clean.ipynb` to Google Colab
- Or open directly: File → Open notebook → Upload

**2. Enable GPU**
```
Runtime → Change runtime type → Hardware accelerator → GPU (T4)
```

**3. Update Clip Settings (Cell 2)**
```python
# Change this to match your number of clips
CLIPS_TO_DOWNLOAD = [f"clip{i}.mp4" for i in range(1, 49)]
#                                              ↑       ↑
#                                         first    last+1
```

**4. Run All Cells in Order**
- Run cells top to bottom: STEP 1 → STEP 2 → ... → STEP 17
- Each cell tells you what to do next

**5. Name Each Person (Step 16)**
- An interactive widget appears
- Look at the face images shown
- Type the person's name → click Save
- Moves automatically to next group

**6. Get Your Reports (Step 17)**
Reports appear in your Google Drive:
- `person_detailed_timeline.csv`
- `person_summary_report.csv`
- `merge_report.csv`

---

## 📋 Cell-by-Cell Guide

| # | Cell Name | What It Does | Time |
|---|-----------|-------------|------|
| 1 | SETUP | Install packages, verify GPU | ~3 min |
| 2 | DOWNLOAD CLIPS | Download videos from Google Drive | varies |
| 3 | EXTRACT FRAMES | Save 1 frame per second per clip | ~5 min/clip |
| 4 | INSTALL MEDIAPIPE | Download face detection model | ~1 min |
| 5 | FACE DETECTION | Detect & crop faces from frames | ~2 min/clip |
| 6 | SAVE TO DRIVE | Backup cropped faces (crash protection) | ~10 min |
| 7 | PREVIEW *(optional)* | Visual quality check of detected faces | instant |
| 8 | PHASH FILTER | Remove near-duplicate face images | ~5 min |
| 9 | VISUAL CHECK *(optional)* | See which faces were kept vs removed | instant |
| 10 | ARCFACE EMBEDDINGS | Convert faces to 512D fingerprints | ~20 min/batch |
| 11 | COMBINE BATCHES | Merge all 5 batch files into one | ~2 min |
| 12 | HDBSCAN CLUSTERING | Group similar faces → unique persons | ~10 min |
| 13 | QUICK FILTER | Set minimum faces per group (default: 20) | instant |
| 14 | CENTROID MERGE | Merge fragmented groups of same person | ~2 min |
| 15 | LOAD RESULTS | Reload from Drive if session restarted | ~1 min |
| 16 | NAME GROUPS | Interactive widget to name each person | varies |
| 17 | TIMELINE REPORT | Generate all CSV reports | ~5 min |
| — | FAST LOAD | Recovery cell if Colab disconnects | ~3 min |

---

## ⚙️ Key Settings

### Face Detection (Cell 5)
```python
MIN_CONFIDENCE = 0.7   # Detection strictness
                       # 0.5 = more faces (may include false positives)
                       # 0.7 = balanced ✅ RECOMMENDED
                       # 0.9 = very strict (may miss real faces)

PADDING = 0.3          # Border around each face crop
                       # 0.3 = 30% extra border ✅ RECOMMENDED

MIN_FACE_SIZE = 60     # Minimum face size in pixels
```

### ArcFace Embeddings (Cell 10)
```python
CURRENT_BATCH = 'batch_01'   # Change each run:
                              # batch_01 = clips  1-10
                              # batch_02 = clips 11-20
                              # batch_03 = clips 21-30
                              # batch_04 = clips 31-40
                              # batch_05 = clips 41-48
```

### Clustering (Cell 12 + 13)
```python
MIN_FACES_THRESHOLD = 20    # Minimum appearances to keep a group
                             # Lower = more groups (including rare people)
                             # Higher = only frequent appearances
```

### Centroid Merge (Cell 14)
```python
SIMILARITY_THRESHOLD = 0.85  # How similar two groups must be to merge
                              # 0.85 = balanced ✅ RECOMMENDED
                              # 0.90 = conservative (fewer merges)
                              # 0.80 = aggressive (more merges)
```

---

## 📂 Output Files

### person_detailed_timeline.csv
Every single appearance of every person:
```
Person | Clip | From_Timestamp | To_Timestamp | Duration_sec
Shahzaib Khanzada | clip1 | 02:34 | 03:15 | 41
Shahzaib Khanzada | clip1 | 08:12 | 09:04 | 52
...
```

### person_summary_report.csv
Summary per person:
```
Person | Total_Faces | Total_Appearances | Total_Clips | Total_Time_Screen
Shahzaib Khanzada | 1240 | 87 | 31 | 12min 34sec
...
```

### merge_report.csv
Shows which groups were automatically combined:
```
Person_Name | Groups_Combined | Group_IDs | Status
Shahzaib Khanzada | 3 | [2, 6, 167] | COMBINED
...
```

---

## 🔧 Troubleshooting

### "No GPU found"
```
Runtime → Change runtime type → Hardware accelerator → GPU
Then Runtime → Restart runtime
```

### "Clip not found in Drive"
- Verify the clip filename matches exactly (e.g. `clip1.mp4`)
- Ensure the file is shared with the service account email

### "Not enough embeddings to cluster"
- Check that batches completed successfully (Cell 10)
- Verify `combined_embeddings.pkl` exists on Drive

### "Session disconnected"
Run the **FAST LOAD** cell at the bottom — it restores everything from Drive in ~3 minutes without redoing frames or detection.

### High noise rate (>25%)
- Reduce `MIN_CONFIDENCE` to `0.6` in Cell 5
- Reduce `MIN_FACE_SIZE` to `40` in Cell 5
- Re-run from Cell 5

### Too few persons detected
- Reduce `MIN_FACES_THRESHOLD` from `20` to `10` in Cell 13

---

## 🧠 How It Works (Technical)

### Face Detection
**MediaPipe BlazeFace** — Google's fast face detector. Runs at real-time speeds and handles multiple faces per frame. Confidence threshold 0.7 filters out false positives while keeping real faces.

### Duplicate Removal
**Perceptual Hashing (pHash)** — Converts each face to a 64-bit fingerprint based on its visual appearance. Near-identical faces (same person, adjacent frames) produce nearly identical hashes and are removed.

### Face Embeddings
**ArcFace (buffalo_l model)** — State-of-the-art face recognition model. Converts each face into a 512-dimensional vector where the distance between vectors reflects identity similarity. Same person = close vectors; different people = far vectors.

### Clustering
**HDBSCAN** — Density-based clustering that finds natural groupings in the embedding space. Parameters auto-tuned by testing 4 combinations and selecting the best composite score.

### Timestamp Calculation
Frames are extracted at 1 frame per second, so frame number directly equals seconds:
```python
def frame_to_timestamp(frame_num):
    minutes = int(frame_num) // 60
    seconds = int(frame_num) % 60
    return f"{minutes:02d}:{seconds:02d}"
# frame_0125 → "02:05" (2 minutes 5 seconds)
```

---

## 📦 Dependencies

```
mediapipe          # Face detection (BlazeFace)
insightface        # Face recognition (ArcFace)
onnxruntime-gpu    # GPU inference for ArcFace
hdbscan            # Clustering algorithm
opencv-python      # Image processing
imagehash          # Perceptual hashing
scikit-learn       # Normalization, metrics
pandas             # CSV report generation
tqdm               # Progress bars
```

All installed automatically in Cell 1 and Cell 10.

---

## ⚠️ Important Notes

- **Google Colab resets** after ~12 hours. Always save to Drive after each major step.
- **Cell 10 runs 5 times** (one per batch). Change `CURRENT_BATCH` each time.
- **Cell 16 is manual** — you name each person group using the interactive widget.
- **Same name = combined** — naming two groups the same automatically merges their timelines.


