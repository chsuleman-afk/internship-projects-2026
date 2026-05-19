Sir,

Please find below the traffic monitoring system files and instructions.

---

**Step 1 — Install dependencies (run this once)**

```
pip install ultralytics opencv-python torch torchvision
```

---

**Step 2 — Download model weights**

Please download these two files and place them in the same folder as `detecttraffic.py`

- Model 1: https://drive.google.com/file/d/1iUHhr7mlXwKGkxVnvCB5mTUwZfiAldvL/view?usp=sharing
- Model 2: https://drive.google.com/file/d/1aJsWVQlLGe9sPIO1nkb2cL1qbBeDYO3s/view?usp=sharing

---

**Step 3 — Run the system**

For a video file:
```
python detecttraffic.py video "D:\videos\traffic.mp4"
```

For a live IP camera:
```
python detecttraffic.py ipcam 172.20.22.34 username password
```

Press **Q** to stop.

---

Output video and CSV report will be saved automatically in the same folder as your input video.
