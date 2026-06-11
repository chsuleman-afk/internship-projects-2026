# 🚦 Pakistani Traffic Monitoring System — YOLOv8 + ByteTrack

A real-time traffic monitoring and vehicle detection system built for 
dense urban Pakistani traffic using YOLOv8l and ByteTrack tracker. 
Developed and tested on Google Colab with NVIDIA T4 GPU.

---

## 📌 Project Overview

This system analyzes traffic footage from an elevated camera mounted 
on a bridge in Karachi, Pakistan. It detects, tracks, and counts 
all moving objects in the scene while extracting useful attributes 
for each vehicle.

---

## ✅ Features

- Vehicle detection and classification
  - Car, Motorcycle, Bus, Truck, Bicycle, Pedestrian
  - Custom rickshaw detection logic for South Asian traffic
- Bidirectional traffic counting
  - Towards camera and away from camera
- Virtual lane zone assignment
  - Left lane, center lane, right lane per road section
- Vehicle color detection
  - White, black, silver, red, blue, green, yellow, orange
- Speed estimation in km/h
- Unique vehicle tracking using ByteTrack
- Annotated output video with live dashboard
- CSV report with per-vehicle data
- Visual analysis charts

---

## 🎯 Results Achieved

| Metric | Value |
|---|---|
| Video duration | 9.3 minutes |
| Total frames processed | 16,725 |
| Total detections | 213,553 |
| Unique vehicles tracked | 5,456 |
| Total vehicles counted | 2,131 |
| Processing time | 11.4 minutes on T4 GPU |

### Vehicle Breakdown

| Vehicle Type | Towards Camera | Away from Camera | Total |
|---|---|---|---|
| Pedestrian | 799 | 360 | 1159 |
| Motorcycle | 315 | 147 | 462 |
| Car | 275 | 80 | 355 |
| Truck | 36 | 22 | 58 |
| Rickshaw | 33 | 19 | 52 |
| Bicycle | 24 | 14 | 38 |
| Bus | 5 | 2 | 7 |

---

## 🛠️ Technology Stack

- Python 3.10+
- YOLOv8l — Object detection and classification
- ByteTrack — Multi object tracking
- OpenCV — Video processing
- Google Colab T4 GPU — Processing environment
- Google Drive — Storage
- Pandas — Data analysis
- Matplotlib — Visualization

---

## 📁 Project Structure
pakistani-traffic-monitoring-yolov8/
│
├── traffic_monitoring.ipynb    # Main Colab notebook
├── README.md                   # Project documentation
├── requirements.txt            # Required libraries
│
└── outputs/
├── traffic_charts.png          # Analysis charts
├── sample_annotated_frames.png # Sample detections
├── traffic_statistics.csv      # Aggregate stats
└── traffic_summary.txt         # Text summary

---

## 🚀 How to Run

### Prerequisites
- Google Account with Google Drive
- Google Colab (free tier works)
- Enable T4 GPU: Runtime → Change runtime type → T4 GPU

### Steps

1. Clone this repository
```bash
git clone https://github.com/YOUR_USERNAME/pakistani-traffic-monitoring-yolov8.git
```

2. Upload notebook to Google Colab

3. Add your video file to Google Drive
