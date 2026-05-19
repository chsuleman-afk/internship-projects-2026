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
# ════════════════════════════════

SHOW_PREVIEW      = True
SAVE_VIDEO        = True
DETECT_SPEED      = True
DETECT_OCCUPANCY  = True

DETECT_CLASSES = [
    'car',
    'motorcycle',
    'bus',
    'truck',
    'rickshaw',
    'loading_van',
    'van'
]

LOG_INTERVAL_MINUTES = 10

# ════════════════════════════════
# ── PERFORMANCE CONFIGURATION ──
# ════════════════════════════════

FRAME_SKIP     = 2
IMGSZ          = 1280
CONF_THRESHOLD = 0.40

# ════════════════════════════════
# SYSTEM CONFIG
# ════════════════════════════════

SCRIPT_DIR            = os.path.dirname(os.path.abspath(__file__))
CUSTOM_MODEL_PATH     = os.path.join(SCRIPT_DIR, "custom_best_n.pt")
CLASSIFIER_MODEL_PATH = os.path.join(SCRIPT_DIR, "moto_classifier_v3.pt")

IOU_THRESHOLD    = 0.45
FRAME_WIDTH      = 1920
FRAME_HEIGHT     = 1080
FPS              = 60.0
COUNTING_LINE_Y  = int(1080 * 0.72)
FRAME_CENTER_X   = 960
PIXEL_TO_METER   = 0.011
SPEED_SMOOTH_N   = 5
CLASSIFIER_EVERY = 15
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

DEVICE = 0 if torch.cuda.is_available() else 'cpu'
if DEVICE == 'cpu':
    print("WARNING: No GPU detected. Running on CPU.")
    print("WARNING: Real time processing not possible on CPU.")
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

classifier_model = None
if DETECT_OCCUPANCY and 'motorcycle' in DETECT_CLASSES:
    if not os.path.exists(CLASSIFIER_MODEL_PATH):
        print(f"WARNING: Classifier not found.")
        print(f"Occupancy detection disabled.")
        DETECT_OCCUPANCY = False
    else:
        classifier_model = YOLO(CLASSIFIER_MODEL_PATH)
        classifier_model.to(DEVICE)
        print(f"Classifier model       : loaded")
else:
    print(f"Classifier model       : disabled")

print(f"Warming up...")
dummy = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3),
                 dtype=np.uint8)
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

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR,
    f"{BASE_NAME}_output_{TIMESTAMP}.mp4"
) if SAVE_VIDEO else None

# ── Two professional output files ──
SUMMARY_TXT = os.path.join(
    OUTPUT_DIR,
    f"{BASE_NAME}_summary_{TIMESTAMP}.txt"
)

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
           counters['towards'][l] +
           counters['away'][l] > 0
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
            color = CLASS_COLORS.get(label,
                                     (255, 255, 255))
            cv2.putText(frame,
                        f"{label[:10]}: {t+a}  "
                        f"T:{t} A:{a}",
                        (6, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50, color, 2)
            y += 24

            if label == 'motorcycle' and show_occupancy:
                cv2.putText(
                    frame,
                    f"  1 Person : {occupancy_counters[0]}",
                    (6, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 158, 26), 1)
                y += 20
                cv2.putText(
                    frame,
                    f"  2 Persons: {occupancy_counters[1]}",
                    (6, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 102, 204), 1)
                y += 20
                cv2.putText(
                    frame,
                    f"  3 Persons: {occupancy_counters[2]}",
                    (6, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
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


def save_summary_report(counters, occupancy_counters,
                        duration_secs, source_name,
                        output_path):
    """
    Save clean professional one page summary report
    as plain text file
    """
    total_towards = sum(counters['towards'].values())
    total_away    = sum(counters['away'].values())
    total_all     = total_towards + total_away

    mins = int(duration_secs // 60)
    secs = int(duration_secs % 60)

    lines = []
    lines.append("=" * 50)
    lines.append("   TRAFFIC MONITORING SUMMARY REPORT")
    lines.append("=" * 50)
    lines.append(f"Generated     : "
                 f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Source        : "
                 f"{os.path.basename(source_name)}")
    lines.append(f"Duration      : {mins}m {secs}s")
    lines.append(f"Total Vehicles: {total_all:,}")
    lines.append("")
    lines.append("-" * 50)
    lines.append("VEHICLE COUNTS")
    lines.append("-" * 50)

    all_labels = [
        'car', 'motorcycle', 'bus', 'truck',
        'rickshaw', 'loading_van', 'van'
    ]

    for label in all_labels:
        if label not in DETECT_CLASSES:
            continue
        t = counters['towards'].get(label, 0)
        a = counters['away'].get(label, 0)
        if t + a > 0:
            lines.append(
                f"{label.replace('_', ' ').title():<14}: "
                f"{t+a:>5}   "
                f"(T:{t:<5} A:{a:<5})"
            )

    if DETECT_OCCUPANCY and classifier_model is not None:
        lines.append("")
        lines.append("-" * 50)
        lines.append("MOTORCYCLE OCCUPANCY")
        lines.append("-" * 50)
        lines.append(
            f"{'1 Person':<14}: "
            f"{occupancy_counters[0]:>5}"
        )
        lines.append(
            f"{'2 Persons':<14}: "
            f"{occupancy_counters[1]:>5}"
        )

        violation = occupancy_counters[2]
        violation_line = (
            f"{'3 Persons':<14}: "
            f"{violation:>5}"
        )
        if violation > 0:
            violation_line += "   ⚠ VIOLATION"
        lines.append(violation_line)

    lines.append("")
    lines.append("=" * 50)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    print(f"Summary report saved   : {output_path}")


# ════════════════════════════════
# OPEN VIDEO SOURCE
# ════════════════════════════════

print(f"\nOpening source...")
cap = cv2.VideoCapture(SOURCE)

if not cap.isOpened():
    print(f"ERROR: Cannot open source: {SOURCE}")
    if IS_LIVE:
        print(f"Check IP, username, password "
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

# ── Unique ID tracking ──
# counted_ids: stores track_id of every vehicle
# that has already crossed the counting line
# Once an ID is in this set it will NEVER be
# counted again no matter how many frames it appears
counted_ids     = set()
tracked_objects = {}
occupancy_cache = {}

# Rolling log setup
log_index        = 1
log_interval_sec = LOG_INTERVAL_MINUTES * 60
log_file, log_writer, current_log_path = open_log_file(
    log_index
)
log_start_time = time.time()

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

    processed  += 1
    frame_start = time.time()

    # Auto detect frame dimensions
    FRAME_HEIGHT, FRAME_WIDTH = frame.shape[:2]
    COUNTING_LINE_Y = int(FRAME_HEIGHT * 0.72)
    FRAME_CENTER_X  = FRAME_WIDTH // 2
    MAX_BOX_AREA    = FRAME_WIDTH * FRAME_HEIGHT * 0.15

    # ── Rolling log rotation ──
    elapsed_log = time.time() - log_start_time
    if elapsed_log >= log_interval_sec:
        log_file.close()
        print(f"Log saved              : {current_log_path}")
        log_index     += 1
        log_file, log_writer, current_log_path = \
            open_log_file(log_index)
        log_start_time = time.time()

    # ── Run detection with ByteTrack ──
    try:
        results = detection_model.track(
            source  = frame,
            imgsz   = IMGSZ,
            conf    = CONF_THRESHOLD,
            iou     = IOU_THRESHOLD,
            classes = TARGET_IDS,
            device  = DEVICE,
            tracker = "bytetrack.yaml",
            persist = True,
            verbose = False
        )
    except Exception as e:
        print(f"Detection error frame {frame_num}: {e}")
        continue

    # ── Draw counting line ──
    cv2.line(frame,
             (0, COUNTING_LINE_Y),
             (FRAME_WIDTH, COUNTING_LINE_Y),
             (0, 0, 255), 2)

    if results[0].boxes is not None:
        for box in results[0].boxes:
            try:
                # ── Skip if no track ID assigned ──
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

                color = CLASS_COLORS.get(
                    label, (255, 255, 255)
                )

                # ── Size filter ──
                if bw * bh > MAX_BOX_AREA:
                    continue
                if bw > FRAME_WIDTH * 0.35:
                    continue
                if bh > FRAME_HEIGHT * 0.35:
                    continue

                # ── Update tracker ──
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

                # ── Log to rolling CSV ──
                direction_str = (
                    'towards' if cx < FRAME_CENTER_X
                    else 'away'
                )
                log_writer.writerow([
                    datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"),
                    frame_num, track_id, label,
                    round(conf, 3), speed,
                    cx, cy, direction_str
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

                # ══════════════════════════════════════
                # UNIQUE ID COUNTING
                # Each track_id counted ONLY ONCE
                # when it crosses the counting line
                # ByteTrack ensures same vehicle keeps
                # same ID across all frames
                # ══════════════════════════════════════
                if (abs(cy - COUNTING_LINE_Y) <= 8
                        and track_id not in counted_ids):
                    counted_ids.add(track_id)
                    tracked_objects[track_id][
                        'counted'] = True
                    direction = (
                        'towards'
                        if cx < FRAME_CENTER_X
                        else 'away'
                    )
                    counters[direction][label] += 1
                    if (label == 'motorcycle' and
                            occ_id is not None):
                        occupancy_counters[occ_id] += 1

                # ── Draw bounding box ──
                cv2.rectangle(frame,
                              (x1, y1), (x2, y2),
                              color, 2)

                # ── Draw ID on box ──
                cv2.putText(frame,
                            f"#{track_id}",
                            (x2 - 30, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.35, (255, 255, 255), 1)

                # ── Draw label and occupancy ──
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
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50, 2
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
                    cv2.putText(frame,
                                f"{label[:8]}",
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
                print(f"Box error frame "
                      f"{frame_num}: {e}")
                continue

    frame = draw_dashboard(
        frame, counters, occupancy_counters,
        frame_num, total_f
    )

    frame_time = (time.time() - frame_start) * 1000
    frame_times.append(frame_time)

    if SAVE_VIDEO and out_writer is not None:
        out_writer.write(frame)

    if SHOW_PREVIEW:
        cv2.imshow(
            'Traffic Monitor — Q to quit', frame
        )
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

# ════════════════════════════════
# CLEANUP
# ════════════════════════════════

cap.release()
if out_writer is not None:
    out_writer.release()
if SHOW_PREVIEW:
    cv2.destroyAllWindows()

log_file.close()
print(f"Final log saved        : {current_log_path}")

# ════════════════════════════════
# CALCULATE DURATION
# ════════════════════════════════

total_time    = time.time() - start_time
duration_secs = (frame_num / src_fps) if src_fps > 0 else 0

# ════════════════════════════════
# SAVE SUMMARY REPORT
# ════════════════════════════════

save_summary_report(
    counters,
    occupancy_counters,
    duration_secs,
    SOURCE,
    SUMMARY_TXT
)

# ════════════════════════════════
# FINAL CONSOLE OUTPUT
# ════════════════════════════════

avg_ft       = np.mean(frame_times) if frame_times else 0
achieved_fps = 1000 / avg_ft if avg_ft > 0 else 0

total_towards = sum(counters['towards'].values())
total_away    = sum(counters['away'].values())
total_all     = total_towards + total_away

print("\n" + "="*55)
print("PROCESSING COMPLETE")
print("="*55)
print(f"Frames processed       : {processed}")
print(f"Processing time        : {total_time/60:.1f} min")
print(f"Achieved FPS           : {achieved_fps:.1f}")
print(f"Unique vehicles counted: {total_all}")
print(f"\nOUTPUT FILES")
if SAVE_VIDEO:
    print(f"   Video    : {OUTPUT_VIDEO}")
print(f"   Summary  : {SUMMARY_TXT}")
print(f"   Logs     : {LOG_FOLDER}")
print("="*55)
