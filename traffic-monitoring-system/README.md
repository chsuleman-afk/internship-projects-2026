# Traffic Monitoring System — Quick README

## Run With Video File

```bash
python detecttraffic.py video "D:\videos\traffic.mp4"
```

---

## Run With Live IP Camera

```bash
python detecttraffic.py ipcam CAMERA_IP USERNAME PASSWORD
```

Example:

```bash
python detecttraffic.py ipcam 172.20.22.34 admin admin123
```

---

# Main Feature Settings

These settings are inside `detecttraffic.py`.

---

# SHOW_PREVIEW

```python
SHOW_PREVIEW = True
```

## True

* Opens live preview window
* Shows detections in real time
* Press `Q` to quit

## False

* No preview window
* Faster processing

---

# SAVE_VIDEO

```python
SAVE_VIDEO = True
```

## True

* Saves processed output video
* Includes:

  * vehicle detections
  * tracking IDs
  * speed estimation
  * counting line
  * dashboard
  * motorcycle occupancy

## False

* No output video saved
* Faster processing
* Less disk usage

---

# DETECT_SPEED

```python
DETECT_SPEED = True
```

## True

* Estimates vehicle speed in km/h
* Displays speed below each vehicle

## False

* Disables speed estimation
* Slightly improves performance

---

# DETECT_OCCUPANCY

```python
DETECT_OCCUPANCY = True
```

## True

* Detects motorcycle occupancy:

  * 1 Person
  * 2 Persons
  * 3 Persons

## False

* Occupancy classifier disabled
* Vehicle detection continues normally

---

# FRAME_SKIP

```python
FRAME_SKIP = 2
```

Controls frame sampling.

Examples:

* 1 = process every frame
* 2 = process every second frame
* 3 = process every third frame

Lower values:

* Better tracking
* Better speed estimation
* Slower processing

Higher values:

* Faster processing
* More tracking errors possible

---

# IMGSZ

```python
IMGSZ = 640
```

Input image size used by YOLO.

Lower values:

* Faster inference
* Lower GPU usage

Higher values:

* Better small object detection
* Slower processing

Recommended value:

```python
IMGSZ = 640
```

---

# Per-Class Confidence Thresholds

```python
CLASS_CONF_THRESHOLDS = {
    'bus'        : 0.35,
    'car'        : 0.45,
    'loading_van': 0.35,
    'motorcycle' : 0.45,
    'pedestrian' : 0.45,
    'rickshaw'   : 0.45,
    'truck'      : 0.35,
    'van'        : 0.35,
}
```

Each class has its own confidence threshold.

Example:

* Cars require 0.45 confidence
* Trucks require 0.35 confidence
* Pedestrians require 0.45 confidence

This provides better control than using one global threshold.

---

# Vehicle Classes

The system currently detects:

* Car
* Motorcycle
* Bus
* Truck
* Rickshaw
* Loading Van
* Van
* Pedestrian

---

# Speed Estimation

Speed is estimated using:

* Vehicle tracking history
* Frame timestamps
* Perspective-based pixel-to-meter calibration

Calibration values:

```python
PIXEL_TO_METER_TOP    = 0.0272
PIXEL_TO_METER_MIDDLE = 0.0213
PIXEL_TO_METER_BOTTOM = 0.0120
```

Features:

* Perspective correction
* Stationary vehicle filtering
* EMA smoothing
* Maximum speed limit protection

---

# Vehicle Tracking IDs

The system uses ByteTrack internally.

For cleaner reports and video display:

* Internal ByteTrack IDs are mapped to custom IDs
* IDs start from 1
* Same displayed ID appears in:

  * video
  * CSV report

Example:

```text
Car #1
Motorcycle #2
Bus #3
```

Note:

ID numbers may contain gaps because some detected vehicles never cross the counting line and therefore do not appear in final reports.

---

# Counting Logic

Vehicles are counted when they cross the counting line.

Directions:

* Towards
* Away

Counts are displayed:

* On dashboard
* In TXT report
* In CSV report

---

# Dashboard Information

The dashboard displays:

* Processing mode
* Progress
* Vehicle counts
* Direction counts
* Motorcycle occupancy statistics

---

# Generated Output Files

The system automatically generates:

## Output Video

```text
<video_name>_output_<timestamp>.mp4
```

Contains:

* detections
* tracking
* speed
* occupancy
* dashboard

---

## Vehicle CSV Report

```text
<video_name>_vehicles_<timestamp>.csv
```

Contains:

* Vehicle ID
* Timestamp
* Vehicle class
* Direction
* Average speed
* Duration
* Occupancy (motorcycles)

---

## Summary TXT Report

```text
<video_name>_report_<timestamp>.txt
```

Contains:

* Video information
* Processing statistics
* Vehicle counts
* Pedestrian counts
* Occupancy summary
* Per-class confidence thresholds
* Vehicle appearance statistics

---

# Performance Notes

Recommended settings:

```python
FRAME_SKIP = 2
IMGSZ = 640
```

These settings provide a good balance between:

* Detection accuracy
* Tracking stability
* Processing speed

---

# Stop The System

Press:

```text
Q
```

to quit safely.

All reports and output videos will be saved automatically before the program exits.
