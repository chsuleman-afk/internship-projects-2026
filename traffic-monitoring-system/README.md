# Traffic Monitoring System — Quick README

## Run With Video File

```bash id="f8v7m2"
python detecttraffic.py video "D:\videos\traffic.mp4"
```

---

## Run With Live IP Camera

```bash id="h4x1z9"
python detecttraffic.py ipcam CAMERA_IP USERNAME PASSWORD
```

Example:

```bash id="1v0k9f"
python detecttraffic.py ipcam 172.20.22.34 admin admin123
```

---

# Main Feature Settings

These settings are inside `detecttraffic.py`.

---

# SHOW_PREVIEW

```python id="4l1q2o"
SHOW_PREVIEW = True
```

## True

* Opens live preview window
* Shows detections on screen
* Press `Q` to quit

## False

* No preview window
* Processing runs in background only
* Faster performance

---

# SAVE_VIDEO

```python id="5v7n8c"
SAVE_VIDEO = True
```

## True

* Saves processed output video
* Video contains:

  * detections
  * dashboard
  * speed
  * counting
  * occupancy labels

## False

* No output video saved
* Saves storage space
* Faster processing

---

# DETECT_SPEED

```python id="9z6w3k"
DETECT_SPEED = True
```

## True

* Estimates vehicle speed in km/h
* Shows speed below vehicles

## False

* Disables speed estimation
* Improves performance slightly

---

# DETECT_OCCUPANCY

```python id="7m2q8x"
DETECT_OCCUPANCY = True
```

## True

* Detects motorcycle occupancy:

  * 1 Person
  * 2 Persons
  * 3 Persons

## False

* Occupancy classifier disabled
* Only vehicle detection runs

---

# FRAME_SKIP

```python id="3n5r8u"
FRAME_SKIP = 2
```

Controls how many frames are skipped.

## Lower Value

* Better accuracy
* Slower processing

## Higher Value

* Faster processing
* Lower accuracy

Example:

* `1` = process every frame
* `2` = process every second frame

---

# IMGSZ

```python id="8k1f4w"
IMGSZ = 1280
```

Controls input image size.

## Higher Value

* Better small vehicle detection
* Slower processing

## Lower Value

* Faster processing
* Less accurate for distant vehicles

---

# CONF_THRESHOLD

```python id="2q9x6p"
CONF_THRESHOLD = 0.40
```

Detection confidence threshold.

## Higher Value

* Fewer false detections

## Lower Value

* More detections
* May increase false positives

---

# Output Files

The system automatically creates:

## Output Video

(if SAVE_VIDEO=True)

```plaintext id="0o6z2k"
traffic_output.mp4
```

---

## Summary Report

```plaintext id="0b7u5e"
traffic_summary.txt
```

Contains:

* total vehicle count
* class-wise counts
* occupancy summary

---

## CSV Logs

Saved inside:

```plaintext id="2l4w8r"
logs/
```

Contains:

* timestamp
* vehicle ID
* speed
* direction
* coordinates

---

# Detected Vehicle Classes

* Car
* Motorcycle
* Bus
* Truck
* Rickshaw
* Loading Van
* Van

---

# Stop The System

Press:

```plaintext id="7p1c9f"
Q
```

to quit safely.
