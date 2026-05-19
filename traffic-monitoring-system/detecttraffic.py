# ═══════════════════════════════════════════════
# detecttraffic.py
# Traffic Monitoring System
# Usage:
#   python detecttraffic.py video "D:\videos\traffic.mp4"
#   python detecttraffic.py ipcam 172.20.22.34 username password
# ═══════════════════════════════════════════════

import cv2
import torch
import numpy as np
import time
import os
import sys
import argparse
import collections
import csv
from datetime import datetime
from ultralytics import YOLO

# ════════════════════════════════
# ARGUMENT PARSING
# ════════════════════════════════

parser = argparse.ArgumentParser(
    description='Traffic Monitoring System'
)
subparsers = parser.add_subparsers(dest='mode')

video_parser = subparsers.add_parser(
    'video',
    help='Process a recorded video file'
)
video_parser.add_argument(
    'filepath',
    type=str,
    help='Full path to video file'
)

ipcam_parser = subparsers.add_parser(
    'ipcam',
    help='Process live IP camera stream'
)
ipcam_parser.add_argument(
    'ip',
    type=str,
    help='Camera IP address'
)
ipcam_parser.add_argument(
    'username',
    type=str,
    help='Camera username'
)
ipcam_parser.add_argument(
    'password',
    type=str,
    help='Camera password'
)

args = parser.parse_args()

if args.mode is None:
    parser.print_help()
    sys.exit(1)

# ════════════════════════════════
# SOURCE SETUP
# ════════════════════════════════

if args.mode == 'video':
    if not os.path.exists(args.filepath):
        print(f"ERROR: Video file not found: {args.filepath}")
        sys.exit(1)
    SOURCE     = args.filepath
    OUTPUT_DIR = os.path.dirname(os.path.abspath(args.filepath))
    BASE_NAME  = os.path.splitext(
                     os.path.basename(args.filepath)
                 )[0]
    IS_LIVE    = False
    print(f"Mode                   : Video File")
    print(f"Source                 : {args.filepath}")

elif args.mode == 'ipcam':
    SOURCE     = (f"rtsp://{args.username}:{args.password}"
                  f"@{args.ip}:554/stream")
    OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
    BASE_NAME  = f"ipcam_{args.ip.replace('.', '_')}"
    IS_LIVE    = True
    print(f"Mode                   : Live IP Camera")
    print(f"Source                 : {args.ip}")

# ════════════════════════════════
# ── FEATURE CONFIGURATION ──
# Edit these values to control
# system behavior and GPU load
# ════════════════════════════════

# --- Preview Window ---
# True  = show live video window while processing
# False = no window, runs faster, recommended for
#         server or headless deployment
SHOW_PREVIEW = True

# --- Save Output Video ---
# True  = save annotated mp4 to disk
# False = no video saved, only CSV report
#         disable to reduce disk I/O and encoding load
SAVE_VIDEO = True

# --- Speed Detection ---
# True  = estimate and display speed for each vehicle
# False = skip speed calculation, reduces CPU load
DETECT_SPEED = True

# --- Motorcycle Occupancy Classifier ---
# True  = run second model to count persons on motorcycle
#         (1 Person / 2 Persons / 3 Persons)
# False = skip classifier, significantly reduces GPU load
#         motorcycle will just show as motorcycle
DETECT_OCCUPANCY = True

# --- Active Vehicle Classes ---
# Remove any class name you do not want detected
# Fewer classes = less processing load
# Available: car, motorcycle, bus, truck,
#            rickshaw, loading_van, van
DETECT_CLASSES = [
    'car',
    'motorcycle',
    'bus',
    'truck',
    'rickshaw',
    'loading_van',
    'van'
]

# --- Rolling Log File Interval ---
# A new CSV log file is created every N minutes
# Example: 10 = new log file every 10 minutes
# Useful for 24/7 monitoring and shift based reports
LOG_INTERVAL_MINUTES = 10

# ════════════════════════════════
# ── PERFORMANCE CONFIGURATION ──
# Adjust based on your GPU and
# video resolution
# ════════════════════════════════

# --- Frame Skip ---
# 1 = process every frame (maximum accuracy, heaviest load)
# 2 = process every 2nd frame (recommended for GPU)
# 6 = process every 6th frame (~10 FPS, lightest load)
FRAME_SKIP = 2

# --- Inference Image Size ---
# Higher = better detection of small/distant vehicles
# Lower  = faster processing
# Match to your camera resolution:
#   640  for 720p  (1280x720)
#   1280 for 1080p (1920x1080)  ← recommended for this system
#   1536 for 4MP   (2688x1520)
IMGSZ = 1280

# --- Confidence Threshold ---
# Lower = detect more vehicles but more false positives
# Higher = miss some vehicles but more accurate
# Recommended range: 0.35 to 0.50
CONF_THRESHOLD = 0.40

# ════════════════════════════════
# SYSTEM CONFIG — do not change
# unless camera position changes
# ════════════════════════════════

SCRIPT_DIR            = os.path.dirname(os.path.abspath(__file__))
CUSTOM_MODEL_PATH     = os.path.join(SCRIPT_DIR, "custom_best_n.pt")
CLASSIFIER_MODEL_PATH = os.path.join(SCRIPT_DIR, "moto_classifier_v3.pt")

IOU_THRESHOLD    = 0.45
FRAME_WIDTH      = 1920
FRAME_HEIGHT     = 1080
FPS              = 60.0
# Counting line position — 72% down from top of frame
# Change only if camera angle is different
COUNTING_LINE_Y  = int(1080 * 0.72)
FRAME_CENTER_X   = 960
PIXEL_TO_METER   = 0.011
SPEED_SMOOTH_N   = 5
CLASSIFIER_EVERY = 15
# Expand motorcycle box upward 80% to capture rider body
EXPAND_UP        = 0.80
EXPAND_SIDE      = 0.15
MAX_BOX_AREA     = FRAME_WIDTH * FRAME_HEIGHT * 0.15

# ════════════════════════════════
# CLASS DEFINITIONS
# ════════════════════════════════

CUSTOM_CLASSES = {
    0 : 'bus',
    1 : 'car',
    2 : 'loading_van',
    3 : 'motorcycle',
    4 : 'rickshaw',
    5 : 'truck',
    6 : 'van'
}

# Build active target IDs from DETECT_CLASSES
TARGET_IDS = [
    k for k, v in CUSTOM_CLASSES.items()
    if v in DETECT_CLASSES
]

CLASS_COLORS = {
    'bus'         : (80,  80,  255),
    'car'         : (0,   200, 255),
    'loading_van' : (0,   200, 255),
    'motorcycle'  : (0,   165, 255),
    'rickshaw'    : (255, 0,   200),
    'truck'       : (200, 200, 0  ),
    'van'         : (0,   180, 0  ),
}

OCCUPANCY_LABELS = {
    0 : '1 Person',
    1 : '2 Persons',
    2 : '3 Persons'
}

OCCUPANCY_COLORS = {
    0 : (0,   158, 26 ),
    1 : (0,   102, 204),
    2 : (17,  17,  204),
}

# ════════════════════════════════
# DEVICE
# ════════════════════════════════

# GPU strongly recommended — CPU is too slow for real time
# On CPU a 10 minute video takes ~80 minutes to process
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
if DEVICE == 'cpu':
    print("WARNING: No GPU detected. Running on CPU.")
    print("WARNING: Real time processing not possible on CPU.")
    print("WARNING: GPU with CUDA is required for real time.")
else:
    print(f"Device                 : CUDA GPU")

# ════════════════════════════════
# LOAD MODELS
# ════════════════════════════════

print(f"\nLoading models...")

if not os.path.exists(CUSTOM_MODEL_PATH):
    print(f"ERROR: Model not found: {CUSTOM_MODEL_PATH}")
    print(f"Place custom_best_n.pt in same folder as script.")
    sys.exit(1)

detection_model = YOLO(CUSTOM_MODEL_PATH)
detection_model.to(DEVICE)
print(f"Detection model        : loaded")

# Only load classifier if occupancy detection is enabled
classifier_model = None
if DETECT_OCCUPANCY and 'motorcycle' in DETECT_CLASSES:
    if not os.path.exists(CLASSIFIER_MODEL_PATH):
        print(f"WARNING: Classifier not found.")
        print(f"Place moto_classifier_v3.pt in same folder.")
        print(f"Occupancy detection disabled.")
        DETECT_OCCUPANCY = False
    else:
        classifier_model = YOLO(CLASSIFIER_MODEL_PATH)
        classifier_model.to(DEVICE)
        print(f"Classifier model       : loaded")
else:
    print(f"Classifier model       : disabled")

print(f"Warming up...")
dummy = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
detection_model.predict(
    source=dummy, imgsz=IMGSZ,
    conf=CONF_THRESHOLD, device=DEVICE,
    verbose=False
)
print(f"Warmup complete")

# ════════════════════════════════
# PRINT ACTIVE CONFIG
# ════════════════════════════════

print(f"\n── Active Configuration ──")
print(f"Preview window         : {SHOW_PREVIEW}")
print(f"Save video             : {SAVE_VIDEO}")
print(f"Speed detection        : {DETECT_SPEED}")
print(f"Occupancy detection    : {DETECT_OCCUPANCY}")
print(f"Active classes         : {DETECT_CLASSES}")
print(f"Frame skip             : {FRAME_SKIP}")
print(f"Image size             : {IMGSZ}")
print(f"Log interval           : {LOG_INTERVAL_MINUTES} min")

# ════════════════════════════════
# OUTPUT PATHS
# ════════════════════════════════

TIMESTAMP  = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR,
    f"{BASE_NAME}_output_{TIMESTAMP}.mp4"
) if SAVE_VIDEO else None

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    f"{BASE_NAME}_report_{TIMESTAMP}.csv"
)

# Rolling log folder
LOG_FOLDER = os.path.join(OUTPUT_DIR, "logs")
os.makedirs(LOG_FOLDER, exist_ok=True)

# ════════════════════════════════
# HELPER FUNCTIONS
# ════════════════════════════════

def estimate_speed(positions, fps, skip):
    if len(positions) < 2:
        return 0.0
    pts      = list(positions)
    total_px = sum(
        np.sqrt((pts[i][0]-pts[i-1][0])**2 +
                (pts[i][1]-pts[i-1][1])**2)
        for i in range(1, len(pts))
    )
    avg_px = total_px / len(pts)
    speed  = avg_px * PIXEL_TO_METER * (fps/skip) * 3.6
    return round(min(speed, 120.0), 1)

def draw_dashboard(frame, counters, occupancy_counters,
                   frame_num, total_frames):
    all_labels = ['car', 'motorcycle', 'bus', 'truck',
                  'rickshaw', 'loading_van', 'van']

    active_labels = [
        l for l in all_labels
        if l in DETECT_CLASSES and
           counters['towards'][l] + counters['away'][l] > 0
    ]

    show_occupancy = (
        DETECT_OCCUPANCY and
        occupancy_counters[0] +
        occupancy_counters[1] +
        occupancy_counters[2] > 0
    )

    occ_lines  = 3 if show_occupancy else 0
    box_width  = 320
    box_height = (70
                  + len(active_labels) * 24
                  + (occ_lines * 20 + 10
                     if show_occupancy else 0)
                  + 10)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0),
                  (box_width, box_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    y = 24
    cv2.putText(frame, "TRAFFIC MONITOR",
                (6, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (255, 255, 255), 2)

    y += 22
    mode_text = "LIVE" if IS_LIVE else "VIDEO"
    cv2.putText(frame, f"Mode: {mode_text}",
                (6, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.40, (180, 180, 180), 1)

    y += 18
    if not IS_LIVE and total_frames > 0:
        progress = (frame_num / max(total_frames, 1)) * 100
        cv2.putText(frame, f"Progress: {progress:.1f}%",
                    (6, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (180, 180, 180), 1)
    else:
        cv2.putText(frame, f"Frame: {frame_num}",
                    (6, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (180, 180, 180), 1)

    y += 10
    cv2.line(frame, (4, y),
             (box_width-4, y), (80, 80, 80), 1)
    y += 14

    for label in all_labels:
        if label not in DETECT_CLASSES:
            continue
        t = counters['towards'][label]
        a = counters['away'][label]
        if t + a > 0:
            color = CLASS_COLORS.get(label, (255, 255, 255))
            cv2.putText(frame,
                        f"{label[:10]}: {t+a}  T:{t} A:{a}",
                        (6, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50, color, 2)
            y += 24

            if label == 'motorcycle' and show_occupancy:
                cv2.putText(
                    frame,
                    f"  1 Person : {occupancy_counters[0]}",
                    (6, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 158, 26), 1)
                y += 20
                cv2.putText(
                    frame,
                    f"  2 Persons: {occupancy_counters[1]}",
                    (6, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 102, 204), 1)
                y += 20
                cv2.putText(
                    frame,
                    f"  3 Persons: {occupancy_counters[2]}",
                    (6, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (17, 17, 204), 1)
                y += 20

    return frame

def get_log_path(log_index):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(
        LOG_FOLDER,
        f"{BASE_NAME}_log_{ts}_part{log_index:03d}.csv"
    )

def open_log_file(log_index):
    path   = get_log_path(log_index)
    f      = open(path, 'w', newline='')
    writer = csv.writer(f)
    writer.writerow([
        'timestamp', 'frame_num', 'track_id',
        'label', 'conf', 'speed_kmh',
        'cx', 'cy', 'direction'
    ])
    print(f"Log file opened        : {path}")
    return f, writer, path

def save_csv_report(counters, occupancy_counters,
                    output_path):
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['TRAFFIC MONITORING REPORT'])
        writer.writerow(['Generated',
                         datetime.now().strftime(
                             "%Y-%m-%d %H:%M:%S")])
        writer.writerow(['Source', SOURCE])
        writer.writerow([])
        writer.writerow(['VEHICLE BREAKDOWN'])
        writer.writerow(['Vehicle', 'Total',
                         'Towards', 'Away'])
        for label in DETECT_CLASSES:
            t = counters['towards'].get(label, 0)
            a = counters['away'].get(label, 0)
            if t + a > 0:
                writer.writerow([label, t+a, t, a])
        if DETECT_OCCUPANCY:
            writer.writerow([])
            writer.writerow(['MOTORCYCLE OCCUPANCY'])
            writer.writerow(['1 Person',
                             occupancy_counters[0]])
            writer.writerow(['2 Persons',
                             occupancy_counters[1]])
            writer.writerow(['3 Persons',
                             occupancy_counters[2]])
    print(f"CSV report saved       : {output_path}")

# ════════════════════════════════
# OPEN VIDEO SOURCE
# ════════════════════════════════

print(f"\nOpening source...")
cap = cv2.VideoCapture(SOURCE)

if not cap.isOpened():
    print(f"ERROR: Cannot open source: {SOURCE}")
    if IS_LIVE:
        print(f"Check IP, username, password, "
              f"and camera is online.")
    sys.exit(1)

total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
src_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
src_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Resolution             : {src_w}x{src_h}")
print(f"Source FPS             : {src_fps:.1f}")
if not IS_LIVE:
    duration_min = total_f / src_fps / 60
    print(f"Total frames           : {total_f} "
          f"({duration_min:.1f} min)")

# ════════════════════════════════
# VIDEO WRITER
# ════════════════════════════════

out_writer = None
if SAVE_VIDEO:
    fourcc     = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = cv2.VideoWriter(
        OUTPUT_VIDEO, fourcc,
        src_fps / FRAME_SKIP,
        (src_w, src_h)
    )
    print(f"Output video           : {OUTPUT_VIDEO}")
else:
    print(f"Output video           : disabled")

# ════════════════════════════════
# DATA STRUCTURES
# ════════════════════════════════

counters = {
    'towards' : collections.defaultdict(int),
    'away'    : collections.defaultdict(int)
}
occupancy_counters = {0: 0, 1: 0, 2: 0}
counted_ids        = set()
tracked_objects    = {}
occupancy_cache    = {}

# Rolling log setup
log_index        = 1
log_interval_sec = LOG_INTERVAL_MINUTES * 60
log_file, log_writer, current_log_path = open_log_file(
    log_index
)
log_start_time   = time.time()

frame_num   = 0
processed   = 0
start_time  = time.time()
frame_times = []

print(f"\nProcessing started — press Q to quit...\n")

# ════════════════════════════════
# MAIN PROCESSING LOOP
# ════════════════════════════════

while True:
    ret, frame = cap.read()
    if not ret:
        if IS_LIVE:
            print("Stream disconnected. Reconnecting...")
            time.sleep(2)
            cap = cv2.VideoCapture(SOURCE)
            continue
        else:
            break

    frame_num += 1
    if frame_num % FRAME_SKIP != 0:
        continue

    processed   += 1
    frame_start  = time.time()

    # Auto detect frame dimensions
    FRAME_HEIGHT, FRAME_WIDTH = frame.shape[:2]
    COUNTING_LINE_Y = int(FRAME_HEIGHT * 0.72)
    FRAME_CENTER_X  = FRAME_WIDTH // 2

    # ── Rolling log rotation ──
    elapsed_log = time.time() - log_start_time
    if elapsed_log >= log_interval_sec:
        log_file.close()
        print(f"Log saved              : {current_log_path}")
        log_index      += 1
        log_file, log_writer, current_log_path = \
            open_log_file(log_index)
        log_start_time  = time.time()

    try:
        results = detection_model.track(
            source   = frame,
            imgsz    = IMGSZ,
            conf     = CONF_THRESHOLD,
            iou      = IOU_THRESHOLD,
            classes  = TARGET_IDS,
            device   = DEVICE,
            tracker  = "bytetrack.yaml",
            persist  = True,
            verbose  = False
        )
    except Exception as e:
        print(f"Detection error frame {frame_num}: {e}")
        continue

    cv2.line(frame,
             (0, COUNTING_LINE_Y),
             (FRAME_WIDTH, COUNTING_LINE_Y),
             (0, 0, 255), 2)

    if results[0].boxes is not None:
        for box in results[0].boxes:
            try:
                if box.id is None:
                    continue

                track_id     = int(box.id.item())
                x1,y1,x2,y2 = map(int,
                                   box.xyxy[0].tolist())
                cls_id       = int(box.cls.item())
                conf         = float(box.conf.item())
                bw           = x2 - x1
                bh           = y2 - y1
                cx           = (x1 + x2) // 2
                cy           = (y1 + y2) // 2

                if cls_id not in CUSTOM_CLASSES:
                    continue

                label = CUSTOM_CLASSES[cls_id]
                if label not in DETECT_CLASSES:
                    continue

                color = CLASS_COLORS.get(label,
                                         (255, 255, 255))

                if bw * bh > MAX_BOX_AREA:
                    continue
                if bw > FRAME_WIDTH * 0.35:
                    continue
                if bh > FRAME_HEIGHT * 0.35:
                    continue

                if track_id not in tracked_objects:
                    tracked_objects[track_id] = {
                        'positions': collections.deque(
                            maxlen=SPEED_SMOOTH_N),
                        'label'   : label,
                        'counted' : False
                    }
                tracked_objects[track_id][
                    'positions'].append((cx, cy))

                # ── Speed estimation ──
                speed = 0.0
                if DETECT_SPEED:
                    speed = estimate_speed(
                        tracked_objects[track_id][
                            'positions'],
                        src_fps, FRAME_SKIP
                    )

                # ── Log detection to rolling CSV ──
                log_writer.writerow([
                    datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"),
                    frame_num, track_id, label,
                    round(conf, 3), speed,
                    cx, cy,
                    'towards' if cx < FRAME_CENTER_X
                    else 'away'
                ])

                # ── Occupancy classification ──
                occ_id = None
                if (DETECT_OCCUPANCY and
                        label == 'motorcycle' and
                        classifier_model is not None):
                    need_classify = (
                        track_id not in occupancy_cache or
                        frame_num -
                        occupancy_cache[track_id]['frame']
                        >= CLASSIFIER_EVERY
                    )

                    if need_classify:
                        try:
                            exp_up   = int(bh * EXPAND_UP)
                            exp_side = int(bw * EXPAND_SIDE)
                            cx1 = max(0, x1 - exp_side)
                            cy1 = max(0, y1 - exp_up)
                            cx2 = min(FRAME_WIDTH,
                                      x2 + exp_side)
                            cy2 = min(FRAME_HEIGHT, y2)
                            crop = frame[cy1:cy2, cx1:cx2]

                            if (crop.size > 0 and
                                    crop.shape[0] > 20 and
                                    crop.shape[1] > 20):
                                cls_res = \
                                    classifier_model.predict(
                                        source  = crop,
                                        imgsz   = 64,
                                        verbose = False,
                                        device  = DEVICE
                                    )
                                if cls_res:
                                    occ_id = int(
                                        cls_res[0].probs.top1
                                    )
                                    occupancy_cache[
                                        track_id] = {
                                        'result': occ_id,
                                        'frame' : frame_num
                                    }
                        except Exception as e:
                            print(f"Classifier error "
                                  f"track {track_id}: {e}")

                    if track_id in occupancy_cache:
                        occ_id = occupancy_cache[
                            track_id]['result']

                # ── Count at counting line ──
                if (abs(cy - COUNTING_LINE_Y) <= 5
                        and track_id not in counted_ids):
                    counted_ids.add(track_id)
                    direction = ('towards'
                                 if cx < FRAME_CENTER_X
                                 else 'away')
                    counters[direction][label] += 1
                    if (label == 'motorcycle' and
                            occ_id is not None):
                        occupancy_counters[occ_id] += 1

                # ── Draw bounding box ──
                cv2.rectangle(frame,
                              (x1, y1), (x2, y2),
                              color, 2)

                # ── Draw label and occupancy badge ──
                if (label == 'motorcycle' and
                        occ_id is not None and
                        DETECT_OCCUPANCY):
                    occ_text  = OCCUPANCY_LABELS[occ_id]
                    occ_color = OCCUPANCY_COLORS[occ_id]

                    cv2.putText(frame, "motorcycle",
                                (x1, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, color, 2)

                    (tw, th), _ = cv2.getTextSize(
                        occ_text,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2
                    )
                    pad     = 5
                    pill_x1 = x1
                    pill_y1 = y1 - th - 28
                    pill_x2 = x1 + tw + pad * 2
                    pill_y2 = y1 - 22

                    if pill_y1 < 0:
                        pill_y1 = y2 + 4
                        pill_y2 = y2 + th + 14

                    cv2.rectangle(frame,
                                  (pill_x1, pill_y1),
                                  (pill_x2, pill_y2),
                                  occ_color, -1)
                    cv2.putText(frame, occ_text,
                                (pill_x1 + pad,
                                 pill_y2 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.50, (255, 255, 255), 2)
                else:
                    cv2.putText(frame, f"{label[:8]}",
                                (x1, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, color, 2)

                # ── Draw speed ──
                if DETECT_SPEED and speed > 0:
                    cv2.putText(frame,
                                f"{speed}km/h",
                                (x1, y2 + 14),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.38, (255, 255, 255), 1)

            except Exception as e:
                print(f"Box processing error "
                      f"frame {frame_num}: {e}")
                continue

    frame = draw_dashboard(
        frame, counters, occupancy_counters,
        frame_num, total_f
    )

    frame_time = (time.time() - frame_start) * 1000
    frame_times.append(frame_time)

    # ── Save video frame ──
    if SAVE_VIDEO and out_writer is not None:
        out_writer.write(frame)

    # ── Show preview window ──
    if SHOW_PREVIEW:
        cv2.imshow('Traffic Monitor — Q to quit', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nUser quit.")
            break

    if processed % 200 == 0:
        avg_ft   = np.mean(frame_times[-200:])
        curr_fps = 1000 / avg_ft
        total_c  = sum(
            sum(v.values()) for v in counters.values()
        )
        if IS_LIVE:
            print(f"Frame {frame_num} | "
                  f"{avg_ft:.0f}ms | "
                  f"{curr_fps:.1f}FPS | "
                  f"Counted: {total_c}")
        else:
            progress = (frame_num /
                        max(total_f, 1)) * 100
            print(f"Frame {frame_num}/{total_f} "
                  f"({progress:.1f}%) | "
                  f"{avg_ft:.0f}ms | "
                  f"{curr_fps:.1f}FPS | "
                  f"Counted: {total_c}")

cap.release()
if out_writer is not None:
    out_writer.release()
if SHOW_PREVIEW:
    cv2.destroyAllWindows()

# Close final log file
log_file.close()
print(f"Final log saved        : {current_log_path}")

# ════════════════════════════════
# SAVE FINAL CSV REPORT
# ════════════════════════════════

save_csv_report(counters, occupancy_counters, OUTPUT_CSV)

# ════════════════════════════════
# FINAL SUMMARY
# ════════════════════════════════

total_time    = time.time() - start_time
avg_ft        = np.mean(frame_times) if frame_times else 0
achieved_fps  = 1000 / avg_ft if avg_ft > 0 else 0
total_towards = sum(counters['towards'].values())
total_away    = sum(counters['away'].values())
total_all     = total_towards + total_away

print("\n" + "="*55)
print("PROCESSING COMPLETE")
print("="*55)
print(f"Source                 : {args.mode.upper()}")
print(f"Frames processed       : {processed}")
print(f"Processing time        : {total_time/60:.1f} min")
print(f"Achieved FPS           : {achieved_fps:.1f}")
print(f"Vehicles counted       : {total_all}")
print(f"Towards camera         : {total_towards}")
print(f"Away from camera       : {total_away}")
print(f"\nVEHICLE BREAKDOWN")
for label in DETECT_CLASSES:
    t = counters['towards'].get(label, 0)
    a = counters['away'].get(label, 0)
    if t + a > 0:
        print(f"   {label:<12} : {t+a:>4} "
              f"[T:{t} A:{a}]")
if DETECT_OCCUPANCY:
    print(f"\nMOTORCYCLE OCCUPANCY")
    print(f"   1 Person   : {occupancy_counters[0]:>4}")
    print(f"   2 Persons  : {occupancy_counters[1]:>4}")
    print(f"   3 Persons  : {occupancy_counters[2]:>4}")
print(f"\nCSV report             : {OUTPUT_CSV}")
print(f"Log files              : {LOG_FOLDER}")
if SAVE_VIDEO:
    print(f"Output video           : {OUTPUT_VIDEO}")
print("="*55)
