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
import pandas as pd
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
        print(f"ERROR: Video file not found: "
              f"{args.filepath}")
        sys.exit(1)
    SOURCE     = args.filepath
    OUTPUT_DIR = os.path.dirname(
        os.path.abspath(args.filepath)
    )
    BASE_NAME  = os.path.splitext(
        os.path.basename(args.filepath)
    )[0]
    IS_LIVE    = False
    print(f"Mode                   : Video File")
    print(f"Source                 : {args.filepath}")

elif args.mode == 'ipcam':
    SOURCE     = (f"rtsp://{args.username}:"
                  f"{args.password}"
                  f"@{args.ip}:554/stream")
    OUTPUT_DIR = os.path.dirname(
        os.path.abspath(__file__)
    )
    BASE_NAME  = (f"ipcam_"
                  f"{args.ip.replace('.', '_')}")
    IS_LIVE    = True
    print(f"Mode                   : Live IP Camera")
    print(f"Source                 : {args.ip}")

# ════════════════════════════════
# FEATURE CONFIGURATION
# ════════════════════════════════

SHOW_PREVIEW     = True
SAVE_VIDEO       = True
DETECT_SPEED     = True
DETECT_OCCUPANCY = True

DETECT_CLASSES = [
    'car', 'motorcycle', 'bus', 'truck',
    'rickshaw', 'loading_van', 'van', 'pedestrian'
]

# ════════════════════════════════
# PERFORMANCE CONFIGURATION
# ════════════════════════════════

FRAME_SKIP = 2
IMGSZ      = 640

# ════════════════════════════════
# SYSTEM CONFIG
# ════════════════════════════════

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)
CUSTOM_MODEL_PATH     = os.path.join(
    SCRIPT_DIR, "custom_best_n.pt"
)
CLASSIFIER_MODEL_PATH = os.path.join(
    SCRIPT_DIR, "moto_classifier_v3.pt"
)

IOU_THRESHOLD  = 0.45
FRAME_WIDTH    = 1920
FRAME_HEIGHT   = 1080
FPS            = 60.0
COUNTING_LINE_Y = int(FRAME_HEIGHT * 0.72)
FRAME_CENTER_X  = FRAME_WIDTH // 2
SPEED_SMOOTH_N  = 20
CLASSIFIER_EVERY = 15
EXPAND_UP        = 0.80
EXPAND_SIDE      = 0.15
MAX_BOX_AREA     = FRAME_WIDTH * FRAME_HEIGHT * 0.15

# ── Counting tolerance scales with frame height ──
COUNTING_TOLERANCE  = int(FRAME_HEIGHT * 0.012)
STATIONARY_THRESHOLD = int(FRAME_WIDTH * 0.005)
JUMP_THRESHOLD       = int(FRAME_WIDTH * 0.08)

# ── Calibrated pixel to meter values ──
# Calculated from real video using vehicle reference sizes
PIXEL_TO_METER_TOP    = 0.0272
PIXEL_TO_METER_MIDDLE = 0.0213
PIXEL_TO_METER_BOTTOM = 0.0120

# ── Speed limits ──
MAX_SPEED = 150.0

# ════════════════════════════════
# CLASS DEFINITIONS
# ════════════════════════════════

CUSTOM_CLASSES = {
    0 : 'bus',
    1 : 'car',
    2 : 'loading_van',
    3 : 'motorcycle',
    4 : 'pedestrian',
    5 : 'rickshaw',
    6 : 'truck',
    7 : 'van'
}

# ── Per class confidence thresholds ──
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
MIN_CLASS_CONF = min(CLASS_CONF_THRESHOLDS.values())

TARGET_IDS = [
    k for k, v in CUSTOM_CLASSES.items()
    if v in DETECT_CLASSES
]

CLASS_COLORS = {
    'bus'        : (80,  80,  255),
    'car'        : (0,   200, 255),
    'loading_van': (0,   200, 255),
    'motorcycle' : (0,   165, 255),
    'rickshaw'   : (255, 0,   200),
    'truck'      : (200, 200, 0  ),
    'van'        : (0,   180, 0  ),
    'pedestrian' : (0,   255, 255),
}

OCCUPANCY_LABELS = {
    0 : '1 Person',
    1 : '2 Persons',
    2 : '3 Persons'
}

OCCUPANCY_COLORS = {
    0 : (0,   158, 26 ),
    1 : (0,   102, 204),
    2 : (0,   0,   255),
}

# ════════════════════════════════
# DEVICE
# ════════════════════════════════

DEVICE = 0 if torch.cuda.is_available() else 'cpu'
if DEVICE == 'cpu':
    print("WARNING: No GPU detected. Running on CPU.")
else:
    print(f"Device                 : CUDA GPU")

# ════════════════════════════════
# LOAD MODELS
# ════════════════════════════════

print(f"\nLoading models...")

if not os.path.exists(CUSTOM_MODEL_PATH):
    print(f"ERROR: Model not found: {CUSTOM_MODEL_PATH}")
    print(f"Place custom_best_n.pt in same folder.")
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

print(f"Warming up...")
dummy = np.zeros(
    (FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8
)
detection_model.predict(
    source=dummy, imgsz=IMGSZ,
    conf=MIN_CLASS_CONF, device=DEVICE,
    verbose=False
)
print(f"Warmup complete")

# ════════════════════════════════
# HELPER FUNCTIONS
# ════════════════════════════════

def get_pixel_to_meter(cy, frame_height):
    ratio = cy / frame_height
    if ratio < 0.33:
        return PIXEL_TO_METER_TOP
    elif ratio < 0.66:
        return PIXEL_TO_METER_MIDDLE
    else:
        return PIXEL_TO_METER_BOTTOM


def is_stationary(positions):
    if len(positions) < 5:
        return False
    pts     = list(positions)[-5:]
    xs      = [p[0] for p in pts]
    ys      = [p[1] for p in pts]
    x_range = max(xs) - min(xs)
    y_range = max(ys) - min(ys)
    return (x_range < STATIONARY_THRESHOLD and
            y_range < STATIONARY_THRESHOLD)


def estimate_speed(positions, timestamps,
                   cy, frame_height):
    pts = list(positions)
    tms = list(timestamps)

    total_disp = 0.0
    for i in range(1, len(pts)):
        dx = pts[i][0] - pts[i-1][0]
        dy = pts[i][1] - pts[i-1][1]
        total_disp += np.sqrt(dx**2 + dy**2)

    if total_disp < (STATIONARY_THRESHOLD * 1.5):
        return 0.0

    try:
        p2m    = get_pixel_to_meter(cy, frame_height)
        speeds = []

        for i in range(1, len(pts)):
            dx = pts[i][0] - pts[i-1][0]
            dy = pts[i][1] - pts[i-1][1]
            dist_px = np.sqrt(dx**2 + dy**2)

            if dist_px < (STATIONARY_THRESHOLD * 0.3):
                continue

            dist_m = dist_px * p2m
            dt     = tms[i] - tms[i-1]
            if dt <= 0:
                continue

            spd_kmh = (dist_m / dt) * 3.6
            if spd_kmh > MAX_SPEED:
                continue
            speeds.append(spd_kmh)

        if not speeds:
            return 0.0

        ema   = float(np.median(speeds))
        alpha = 0.3
        for s in speeds:
            ema = alpha * s + (1 - alpha) * ema

        if ema < 1.0:
            return 0.0

        return round(min(ema, MAX_SPEED), 1)

    except Exception:
        return 0.0


def frame_to_mmss(frame_num, fps):
    if fps <= 0:
        return "00:00"
    total_seconds = int(frame_num / fps)
    minutes       = total_seconds // 60
    seconds       = total_seconds % 60
    return f"{minutes:02}:{seconds:02}"


def draw_dashboard(frame, counters,
                   occupancy_counters,
                   frame_num, total_frames):
    all_labels = [
        'car', 'motorcycle', 'bus', 'truck',
        'rickshaw', 'loading_van', 'van', 'pedestrian'
    ]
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
    cv2.rectangle(
        overlay, (0, 0),
        (box_width, box_height),
        (0, 0, 0), -1
    )
    cv2.addWeighted(
        overlay, 0.75, frame, 0.25, 0, frame
    )

    y = 24
    cv2.putText(
        frame, "TRAFFIC MONITOR",
        (6, y), cv2.FONT_HERSHEY_SIMPLEX,
        0.75, (255, 255, 255), 2
    )
    y += 22
    mode_text = "LIVE" if IS_LIVE else "VIDEO"
    cv2.putText(
        frame, f"Mode: {mode_text}",
        (6, y), cv2.FONT_HERSHEY_SIMPLEX,
        0.40, (180, 180, 180), 1
    )
    y += 18
    if not IS_LIVE and total_frames > 0:
        progress = (
            frame_num / max(total_frames, 1)
        ) * 100
        cv2.putText(
            frame, f"Progress: {progress:.1f}%",
            (6, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.42, (180, 180, 180), 1
        )
    else:
        cv2.putText(
            frame, f"Frame: {frame_num}",
            (6, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.42, (180, 180, 180), 1
        )
    y += 10
    cv2.line(
        frame, (4, y),
        (box_width-4, y), (80, 80, 80), 1
    )
    y += 14

    for label in all_labels:
        if label not in DETECT_CLASSES:
            continue
        t = counters['towards'][label]
        a = counters['away'][label]
        if t + a > 0:
            color = CLASS_COLORS.get(
                label, (255, 255, 255)
            )
            cv2.putText(
                frame,
                f"{label[:10]}: {t+a}  T:{t} A:{a}",
                (6, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50, color, 2
            )
            y += 24
            if label == 'motorcycle' and show_occupancy:
                cv2.putText(
                    frame,
                    f"  1 Person : "
                    f"{occupancy_counters[0]}",
                    (6, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 158, 26), 1
                )
                y += 20
                cv2.putText(
                    frame,
                    f"  2 Persons: "
                    f"{occupancy_counters[1]}",
                    (6, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 102, 204), 1
                )
                y += 20
                cv2.putText(
                    frame,
                    f"  3 Persons: "
                    f"{occupancy_counters[2]}",
                    (6, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 0, 255), 1
                )
                y += 20
    return frame


def save_reports(counters, occupancy_counters,
                 tracked_objects, full_detection_log,
                 occupancy_cache, counted_ids,
                 duration_secs, total_time,
                 src_fps, output_dir, base_name):

    timestamp   = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )
    txt_path    = os.path.join(
        output_dir,
        f"{base_name}_report_{timestamp}.txt"
    )
    csv_path    = os.path.join(
        output_dir,
        f"{base_name}_vehicles_{timestamp}.csv"
    )

    # ── Build vehicle summary CSV ──
    summary_rows = []
    if full_detection_log:
        det_df = pd.DataFrame(full_detection_log)

        for tid in counted_ids:
            if not isinstance(tid, int):
                continue
            tid_df = det_df[det_df['track_id'] == tid]
            if len(tid_df) == 0:
                continue

            obj   = tracked_objects.get(tid, {})
            label = obj.get('label', 'unknown')

            direction = (
                tid_df['direction']
                .value_counts()
                .index[0]
            )

            nonzero_speeds = tid_df[
                tid_df['speed_kmh'] > 0
            ]['speed_kmh']
            avg_speed = (
                round(nonzero_speeds.mean(), 1)
                if len(nonzero_speeds) > 0
                else 0.0
            )

            first_frame = int(
                tid_df['frame_num'].min()
            )
            last_frame  = int(
                tid_df['frame_num'].max()
            )
            video_ts    = frame_to_mmss(
                first_frame, src_fps
            )
            duration    = round(
                (last_frame - first_frame) / src_fps,
                1
            )

            if label == 'motorcycle':
                occ_data = occupancy_cache.get(
                    tid, {}
                ).get('result', None)
                occupancy = (
                    OCCUPANCY_LABELS.get(
                        occ_data, 'N/A'
                    )
                    if occ_data is not None
                    else 'N/A'
                )
            else:
                occupancy = ''

            clean_id = id_map.get(tid, tid)

            summary_rows.append({
                'first_frame'  : first_frame,
                'vehicle_id'   : clean_id,
                'timestamp'    : video_ts,
                'label'        : label,
                'direction'    : direction,
                'avg_speed_kmh': avg_speed,
                'duration_sec' : duration,
                'occupancy'    : occupancy,
            })

        summary_rows.sort(
            key=lambda x: x['first_frame']
        )

        if summary_rows:
            final_df = pd.DataFrame(summary_rows)[[
                'vehicle_id', 'timestamp', 'label',
                'direction', 'avg_speed_kmh',
                'duration_sec', 'occupancy'
            ]]
            final_df.to_csv(csv_path, index=False)
            print(
                f"Vehicle CSV saved      : {csv_path}"
            )

    # ── Build summary TXT ──
    all_labels = [
        'car', 'motorcycle', 'bus', 'truck',
        'rickshaw', 'loading_van', 'van', 'pedestrian'
    ]

    ped_total = (
        counters['towards'].get('pedestrian', 0) +
        counters['away'].get('pedestrian', 0)
    )
    vehicle_total = (
        sum(counters['towards'].values()) +
        sum(counters['away'].values()) -
        ped_total
    )
    total_all = vehicle_total + ped_total

    vid_mins  = int(duration_secs // 60)
    vid_secs  = int(duration_secs  % 60)
    proc_mins = int(total_time    // 60)
    proc_secs = int(total_time     % 60)
    avg_ft    = (
        np.mean(frame_times) if frame_times else 0
    )
    achieved_fps = (
        1000 / avg_ft if avg_ft > 0 else 0
    )

    lines = []
    lines.append("=" * 50)
    lines.append(
        "   TRAFFIC MONITORING SUMMARY REPORT"
    )
    lines.append("=" * 50)
    lines.append(
        f"Generated     : "
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    lines.append(
        f"Video         : "
        f"{os.path.basename(SOURCE)}"
    )
    lines.append(
        f"Video Length  : {vid_mins}m {vid_secs}s"
    )
    lines.append(
        f"Processing    : {proc_mins}m {proc_secs}s"
    )
    lines.append(
        f"Processing FPS: {achieved_fps:.1f}"
    )
    lines.append(f"Total Vehicles: {vehicle_total:,}")
    lines.append(
        f"Total Pedestrians: {ped_total:,}"
    )
    lines.append(f"Total Findings: {total_all:,}")
    lines.append("")
    lines.append("-" * 50)
    lines.append("VEHICLE COUNTS")
    lines.append("-" * 50)

    for label in all_labels:
        if label not in DETECT_CLASSES:
            continue
        t    = counters['towards'].get(label, 0)
        a    = counters['away'].get(label, 0)
        conf = CLASS_CONF_THRESHOLDS.get(
            label, MIN_CLASS_CONF
        )
        if t + a > 0:
            lines.append(
                f"{label.replace('_',' ').title():<14}"
                f": {t+a:>5}   "
                f"(Towards:{t:<5} Away:{a:<5}  "
                f"Conf:{conf:.2f})"
            )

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
    lines.append(
        f"{'3 Persons':<14}: "
        f"{occupancy_counters[2]:>5}"
    )
    lines.append("")
    lines.append("-" * 50)
    lines.append("VEHICLE APPEARANCES")
    lines.append(
        "Unique vehicles detected per class"
    )
    lines.append("-" * 50)

    if summary_rows:
        app_df = pd.DataFrame(summary_rows)
        for label in all_labels:
            if label == 'pedestrian':
                continue
            count = len(
                app_df[app_df['label'] == label]
            )
            if count > 0:
                lines.append(
                    f"{label.replace('_',' ').title():<14}"
                    f": {count:>5} vehicles"
                )

    lines.append("")
    lines.append("=" * 50)

    with open(txt_path, 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"Summary TXT saved      : {txt_path}")


# ════════════════════════════════
# OUTPUT PATHS
# ════════════════════════════════

TIMESTAMP    = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR,
    f"{BASE_NAME}_output_{TIMESTAMP}.mp4"
) if SAVE_VIDEO else None

# ════════════════════════════════
# OPEN VIDEO SOURCE
# ════════════════════════════════

print(f"\nOpening source...")
cap = cv2.VideoCapture(SOURCE)

if not cap.isOpened():
    print(f"ERROR: Cannot open source: {SOURCE}")
    sys.exit(1)

total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
src_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
src_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Resolution             : {src_w}x{src_h}")
print(f"Source FPS             : {src_fps:.1f}")
if not IS_LIVE:
    duration_min = total_f / src_fps / 60
    print(
        f"Total frames           : {total_f} "
        f"({duration_min:.1f} min)"
    )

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

# ════════════════════════════════
# DATA STRUCTURES
# ════════════════════════════════

counters = {
    'towards': collections.defaultdict(int),
    'away'   : collections.defaultdict(int)
}
occupancy_counters  = {0: 0, 1: 0, 2: 0}
counted_ids         = set()
tracked_objects     = {}
occupancy_cache     = {}
id_map              = {}
next_id             = [1]
full_detection_log  = []
frame_num           = 0
processed           = 0
start_time          = time.time()
frame_times         = []

# ── UI constants ──
ui_font      = cv2.FONT_HERSHEY_SIMPLEX
ui_scale     = 0.55
ui_thickness = 1
ui_box_h     = 40
(max_tw, _), _ = cv2.getTextSize(
    "motorcycle #999",
    ui_font, ui_scale, ui_thickness
)
fixed_box_w = max_tw + 16

# ── Recalculate config from actual frame size ──
FRAME_HEIGHT        = src_h
FRAME_WIDTH         = src_w
COUNTING_LINE_Y     = int(src_h * 0.72)
FRAME_CENTER_X      = src_w // 2
COUNTING_TOLERANCE  = int(src_h * 0.012)
STATIONARY_THRESHOLD = int(src_w * 0.005)
MAX_BOX_AREA        = src_w * src_h * 0.15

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

    # ── Detection + Tracking ──
    try:
        results = detection_model.track(
            source  = frame,
            imgsz   = IMGSZ,
            conf    = MIN_CLASS_CONF,
            iou     = IOU_THRESHOLD,
            classes = TARGET_IDS,
            device  = DEVICE,
            tracker = "bytetrack.yaml",
            persist = True,
            verbose = False
        )
    except Exception as e:
        print(
            f"⚠️ Tracker error frame "
            f"{frame_num}: {e}. Skipping."
        )
        continue

    if results[0].boxes is not None:
        for box in results[0].boxes:
            try:
                if box.id is None:
                    continue

                track_id = int(box.id.item())
                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )
                cls_id   = int(box.cls.item())
                conf     = float(box.conf.item())

                if cls_id not in CUSTOM_CLASSES:
                    continue

                label = CUSTOM_CLASSES[cls_id]

                if label not in DETECT_CLASSES:
                    continue

                # Per class confidence filter
                if conf < CLASS_CONF_THRESHOLDS.get(
                    label, MIN_CLASS_CONF
                ):
                    continue

                bw = x2 - x1
                bh = y2 - y1
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                # Size filter
                if bw * bh > MAX_BOX_AREA:
                    continue
                if bw > FRAME_WIDTH * 0.35:
                    continue
                if bh > FRAME_HEIGHT * 0.35:
                    continue

                # ── Create track object ──
                if track_id not in tracked_objects:
                    if track_id not in id_map:
                        id_map[track_id] = next_id[0]
                        next_id[0] += 1
                    tracked_objects[track_id] = {
                        'positions' : collections.deque(
                            maxlen=SPEED_SMOOTH_N
                        ),
                        'timestamps': collections.deque(
                            maxlen=SPEED_SMOOTH_N
                        ),
                        'label'     : label,
                        'counted'   : False
                    }

                tracked_objects[track_id][
                    'positions'
                ].append((cx, cy))
                tracked_objects[track_id][
                    'timestamps'
                ].append(frame_num / src_fps)

                # ── Speed ──
                speed = 0.0
                if DETECT_SPEED:
                    if len(tracked_objects[
                        track_id]['positions']
                    ) >= 6:
                        speed = estimate_speed(
                            tracked_objects[
                                track_id]['positions'],
                            tracked_objects[
                                track_id]['timestamps'],
                            cy, FRAME_HEIGHT
                        )

                # ── Occupancy ──
                occ_id = None
                if (DETECT_OCCUPANCY and
                        label == 'motorcycle' and
                        classifier_model is not None):
                    need_classify = (
                        track_id not in occupancy_cache
                        or (
                            frame_num -
                            occupancy_cache[
                                track_id]['frame']
                            >= CLASSIFIER_EVERY
                        )
                    )
                    if need_classify:
                        try:
                            exp_up   = int(bh * EXPAND_UP)
                            exp_side = int(bw * EXPAND_SIDE)
                            cx1 = max(0, x1 - exp_side)
                            cy1 = max(0, y1 - exp_up)
                            cx2 = min(
                                FRAME_WIDTH, x2 + exp_side
                            )
                            cy2 = min(FRAME_HEIGHT, y2)
                            crop = frame[cy1:cy2, cx1:cx2]
                            if (crop.size > 0 and
                                    crop.shape[0] > 20 and
                                    crop.shape[1] > 20):
                                cls_res = (
                                    classifier_model.predict(
                                        source  = crop,
                                        imgsz   = 64,
                                        verbose = False,
                                        device  = DEVICE
                                    )
                                )
                                if cls_res:
                                    occ_id = int(
                                        cls_res[0].probs.top1
                                    )
                                    occupancy_cache[
                                        track_id
                                    ] = {
                                        'result': occ_id,
                                        'frame' : frame_num
                                    }
                        except Exception as e:
                            print(
                                f"Classifier error "
                                f"track {track_id}: {e}"
                            )
                    if track_id in occupancy_cache:
                        occ_id = occupancy_cache[
                            track_id]['result']

                # ── Counting ──
                direction = (
                    'towards'
                    if cx < FRAME_CENTER_X
                    else 'away'
                )
                if (
                    abs(cy - COUNTING_LINE_Y)
                    <= COUNTING_TOLERANCE
                    and track_id not in counted_ids
                ):
                    counted_ids.add(track_id)
                    tracked_objects[track_id][
                        'counted'
                    ] = True
                    counters[direction][label] += 1
                    if (label == 'motorcycle' and
                            occ_id is not None):
                        occupancy_counters[occ_id] += 1

                # ── Logging ──
                full_detection_log.append({
                    'timestamp' : datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    'frame_num' : frame_num,
                    'track_id'  : track_id,
                    'label'     : label,
                    'speed_kmh' : speed,
                    'cx'        : cx,
                    'cy'        : cy,
                    'direction' : direction
                })

                # ── Drawing ──
                color      = CLASS_COLORS.get(
                    label, (255, 255, 255)
                )
                display_id = id_map.get(
                    track_id, track_id
                )

                cv2.rectangle(
                    frame,
                    (x1, y1), (x2, y2),
                    color, 2
                )

                speed_text = (
                    f"{speed:.1f} km/h"
                    if speed > 0
                    else "stationary"
                )
                cv2.putText(
                    frame, speed_text,
                    (x1 + 4, y2 - 6),
                    ui_font, 0.45,
                    (255, 255, 255), 2
                )

                box_left  = cx - fixed_box_w // 2
                box_right = cx + fixed_box_w // 2

                if (label == 'motorcycle' and
                        occ_id is not None):
                    occ_color = OCCUPANCY_COLORS.get(
                        occ_id, (255, 255, 255)
                    )
                    occ_text  = OCCUPANCY_LABELS.get(
                        occ_id, ''
                    )
                    occ_top    = max(0, y1 - ui_box_h)
                    occ_bottom = y1
                    cv2.rectangle(
                        frame,
                        (box_left, occ_top),
                        (box_right, occ_bottom),
                        occ_color, -1
                    )
                    (tw, _), _ = cv2.getTextSize(
                        occ_text, ui_font,
                        ui_scale, ui_thickness
                    )
                    cv2.putText(
                        frame, occ_text,
                        (box_left +
                         (fixed_box_w - tw) // 2,
                         occ_bottom - 12),
                        ui_font, ui_scale,
                        (0, 0, 0), ui_thickness
                    )
                    lbl_top    = max(
                        0, y1 - ui_box_h * 2
                    )
                    lbl_bottom = max(
                        0, y1 - ui_box_h
                    )
                    cv2.rectangle(
                        frame,
                        (box_left, lbl_top),
                        (box_right, lbl_bottom),
                        color, -1
                    )
                    label_text = (
                        f"{label} #{display_id}"
                    )
                    (tw, _), _ = cv2.getTextSize(
                        label_text, ui_font,
                        ui_scale, ui_thickness
                    )
                    cv2.putText(
                        frame, label_text,
                        (box_left +
                         (fixed_box_w - tw) // 2,
                         lbl_bottom - 12),
                        ui_font, ui_scale,
                        (0, 0, 0), ui_thickness
                    )
                else:
                    box_top    = max(0, y1 - ui_box_h)
                    box_bottom = y1
                    cv2.rectangle(
                        frame,
                        (box_left, box_top),
                        (box_right, box_bottom),
                        color, -1
                    )
                    label_text = (
                        f"{label} #{display_id}"
                    )
                    (tw, _), _ = cv2.getTextSize(
                        label_text, ui_font,
                        ui_scale, ui_thickness
                    )
                    cv2.putText(
                        frame, label_text,
                        (box_left +
                         (fixed_box_w - tw) // 2,
                         box_bottom - 12),
                        ui_font, ui_scale,
                        (0, 0, 0), ui_thickness
                    )

            except Exception as e:
                print(
                    f"Box error frame "
                    f"{frame_num}: {e}"
                )
                continue

    # ── Counting line ──
    cv2.line(
        frame,
        (0, COUNTING_LINE_Y),
        (FRAME_WIDTH, COUNTING_LINE_Y),
        (0, 0, 255), 2
    )

    frame = draw_dashboard(
        frame, counters, occupancy_counters,
        frame_num, total_f
    )

    frame_times.append(
        (time.time() - frame_start) * 1000
    )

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
            sum(v.values())
            for v in counters.values()
        )
        if IS_LIVE:
            print(
                f"Frame {frame_num} | "
                f"{avg_ft:.0f}ms | "
                f"{curr_fps:.1f}FPS | "
                f"Counted: {total_c}"
            )
        else:
            progress = (
                frame_num / max(total_f, 1)
            ) * 100
            print(
                f"Frame {frame_num}/{total_f} "
                f"({progress:.1f}%) | "
                f"{avg_ft:.0f}ms | "
                f"{curr_fps:.1f}FPS | "
                f"Counted: {total_c}"
            )

# ════════════════════════════════
# CLEANUP
# ════════════════════════════════

cap.release()
if out_writer is not None:
    out_writer.release()
if SHOW_PREVIEW:
    cv2.destroyAllWindows()

total_time    = time.time() - start_time
duration_secs = (
    frame_num / src_fps if src_fps > 0 else 0
)

# ════════════════════════════════
# SAVE REPORTS
# ════════════════════════════════

save_reports(
    counters, occupancy_counters,
    tracked_objects, full_detection_log,
    occupancy_cache, counted_ids,
    duration_secs, total_time,
    src_fps, OUTPUT_DIR, BASE_NAME
)

# ════════════════════════════════
# FINAL CONSOLE OUTPUT
# ════════════════════════════════

avg_ft       = np.mean(frame_times) if frame_times else 0
achieved_fps = 1000 / avg_ft if avg_ft > 0 else 0
total_all    = (
    sum(counters['towards'].values()) +
    sum(counters['away'].values())
)

print("\n" + "="*55)
print("PROCESSING COMPLETE")
print("="*55)
print(
    f"Frames processed       : {processed}"
)
print(
    f"Processing time        : "
    f"{total_time/60:.1f} min"
)
print(
    f"Achieved FPS           : {achieved_fps:.1f}"
)
print(
    f"Unique vehicles counted: {total_all}"
)
if SAVE_VIDEO:
    print(f"Video                  : {OUTPUT_VIDEO}")
print("="*55)
