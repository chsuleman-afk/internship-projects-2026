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
    SOURCE       = args.filepath
    OUTPUT_DIR   = os.path.dirname(os.path.abspath(args.filepath))
    BASE_NAME    = os.path.splitext(
                       os.path.basename(args.filepath)
                   )[0]
    IS_LIVE      = False
    print(f"Mode                   : Video File")
    print(f"Source                 : {args.filepath}")

elif args.mode == 'ipcam':
    SOURCE       = (f"rtsp://{args.username}:{args.password}"
                    f"@{args.ip}:554/stream")
    OUTPUT_DIR   = os.path.dirname(os.path.abspath(__file__))
    BASE_NAME    = f"ipcam_{args.ip.replace('.', '_')}"
    IS_LIVE      = True
    print(f"Mode                   : Live IP Camera")
    print(f"Source                 : {args.ip}")

# ════════════════════════════════
# OUTPUT PATHS
# ════════════════════════════════

TIMESTAMP    = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR,
    f"{BASE_NAME}_output_{TIMESTAMP}.mp4"
)
OUTPUT_CSV   = os.path.join(
    OUTPUT_DIR,
    f"{BASE_NAME}_report_{TIMESTAMP}.csv"
)
OUTPUT_LOG   = os.path.join(
    OUTPUT_DIR,
    f"{BASE_NAME}_log_{TIMESTAMP}.csv"
)

# ════════════════════════════════
# CONFIG
# ════════════════════════════════

SCRIPT_DIR            = os.path.dirname(os.path.abspath(__file__))
CUSTOM_MODEL_PATH     = os.path.join(SCRIPT_DIR, "custom_best_n.pt")
CLASSIFIER_MODEL_PATH = os.path.join(SCRIPT_DIR, "moto_classifier_v3.pt")

CONF_THRESHOLD   = 0.40
IOU_THRESHOLD    = 0.45
IMGSZ            = 1280
FRAME_SKIP       = 2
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
TARGET_IDS = [0, 1, 2, 3, 4, 5, 6]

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
print(f"Device                 : "
      f"{'CUDA' if DEVICE == 0 else 'CPU'}")

# ════════════════════════════════
# LOAD MODELS
# ════════════════════════════════

print(f"\nLoading models...")

if not os.path.exists(CUSTOM_MODEL_PATH):
    print(f"ERROR: Model not found: {CUSTOM_MODEL_PATH}")
    print(f"Place custom_best_n.pt in same folder as this script.")
    sys.exit(1)

if not os.path.exists(CLASSIFIER_MODEL_PATH):
    print(f"ERROR: Classifier not found: {CLASSIFIER_MODEL_PATH}")
    print(f"Place moto_classifier_v3.pt in same folder as this script.")
    sys.exit(1)

detection_model  = YOLO(CUSTOM_MODEL_PATH)
classifier_model = YOLO(CLASSIFIER_MODEL_PATH)
detection_model.to(DEVICE)
classifier_model.to(DEVICE)
print(f"Detection model        : custom_best_n.pt")
print(f"Classifier model       : moto_classifier_v3.pt")

print(f"Warming up...")
dummy = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
detection_model.predict(
    source=dummy, imgsz=IMGSZ,
    conf=CONF_THRESHOLD, device=DEVICE,
    verbose=False
)
print(f"Warmup complete")

# ════════════════════════════════
# HELPER FUNCTIONS
# ════════════════════════════════

def estimate_speed(positions, fps, skip):
    if len(positions) < 2:
        return 0.0
    try:
        pts      = list(positions)
        total_px = sum(
            np.sqrt((pts[i][0]-pts[i-1][0])**2 +
                    (pts[i][1]-pts[i-1][1])**2)
            for i in range(1, len(pts))
        )
        avg_px = total_px / len(pts)
        speed  = avg_px * PIXEL_TO_METER * (fps/skip) * 3.6
        return round(min(speed, 120.0), 1)
    except Exception:
        return 0.0

def draw_dashboard(frame, counters, occupancy_counters,
                   frame_num, total_frames, mode):
    all_labels = ['car', 'motorcycle', 'bus', 'truck',
                  'rickshaw', 'loading_van', 'van']

    active_labels = [l for l in all_labels
                     if counters['towards'][l] +
                        counters['away'][l] > 0]

    show_occupancy = (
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

def save_csv_report(counters, occupancy_counters,
                    tracked_objects, output_path):
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)

        writer.writerow(['TRAFFIC MONITORING REPORT'])
        writer.writerow(['Generated', datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S")])
        writer.writerow(['Source', SOURCE])
        writer.writerow([])

        writer.writerow(['VEHICLE BREAKDOWN'])
        writer.writerow(['Vehicle', 'Total',
                         'Towards', 'Away'])
        all_labels = ['car', 'motorcycle', 'bus', 'truck',
                      'rickshaw', 'loading_van', 'van']
        for label in all_labels:
            t = counters['towards'].get(label, 0)
            a = counters['away'].get(label, 0)
            if t + a > 0:
                writer.writerow([label, t+a, t, a])

        writer.writerow([])
        writer.writerow(['MOTORCYCLE OCCUPANCY'])
        writer.writerow(['1 Person',  occupancy_counters[0]])
        writer.writerow(['2 Persons', occupancy_counters[1]])
        writer.writerow(['3 Persons', occupancy_counters[2]])

    print(f"CSV report saved       : {output_path}")

def save_detection_log(detection_records, output_path):
    if detection_records:
        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['frame_num', 'track_id', 'label',
                             'conf', 'speed_kmh', 'cx', 'cy',
                             'direction'])
            for rec in detection_records:
                writer.writerow([
                    rec['frame_num'], rec['track_id'],
                    rec['label'],     rec['conf'],
                    rec['speed_kmh'], rec['cx'],
                    rec['cy'],        rec['direction']
                ])
        print(f"Detection log saved    : {output_path}")
    else:
        print("WARNING: No detection records to save.")

# ════════════════════════════════
# OPEN VIDEO SOURCE
# ════════════════════════════════

print(f"\nOpening source...")
cap = cv2.VideoCapture(SOURCE)

if not cap.isOpened():
    print(f"ERROR: Cannot open source: {SOURCE}")
    print(f"For IP camera check IP address, "
          f"username, password and camera is online.")
    sys.exit(1)

total_f    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
src_fps    = cap.get(cv2.CAP_PROP_FPS)
src_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
src_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Resolution             : {src_w}x{src_h}")
print(f"Source FPS             : {src_fps}")
if not IS_LIVE:
    print(f"Total frames           : {total_f}")

# ════════════════════════════════
# VIDEO WRITER
# ════════════════════════════════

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
    'towards' : collections.defaultdict(int),
    'away'    : collections.defaultdict(int)
}
occupancy_counters = {0: 0, 1: 0, 2: 0}
counted_ids        = set()
tracked_objects    = {}
occupancy_cache    = {}
detection_records  = []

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

    FRAME_HEIGHT, FRAME_WIDTH = frame.shape[:2]
    COUNTING_LINE_Y = int(FRAME_HEIGHT * 0.72)
    FRAME_CENTER_X  = FRAME_WIDTH // 2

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
    except Exception:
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
                x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
                cls_id       = int(box.cls.item())
                conf         = float(box.conf.item())
                bw           = x2 - x1
                bh           = y2 - y1
                cx           = (x1 + x2) // 2
                cy           = (y1 + y2) // 2

                if cls_id not in CUSTOM_CLASSES:
                    continue

                label = CUSTOM_CLASSES[cls_id]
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

                speed = estimate_speed(
                    tracked_objects[track_id]['positions'],
                    src_fps, FRAME_SKIP
                )

                detection_records.append({
                    'frame_num' : frame_num,
                    'track_id'  : track_id,
                    'label'     : label,
                    'conf'      : round(conf, 3),
                    'speed_kmh' : speed,
                    'cx'        : cx,
                    'cy'        : cy,
                    'direction' : ('towards'
                                   if cx < FRAME_CENTER_X
                                   else 'away'),
                })

                occ_id = None
                if label == 'motorcycle':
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
                        except Exception:
                            pass

                    if track_id in occupancy_cache:
                        occ_id = occupancy_cache[
                            track_id]['result']

                if (abs(cy - COUNTING_LINE_Y) <= 5
                        and track_id not in counted_ids):
                    counted_ids.add(track_id)
                    direction = ('towards'
                                 if cx < FRAME_CENTER_X
                                 else 'away')
                    counters[direction][label] += 1
                    if (label == 'motorcycle'
                            and occ_id is not None):
                        occupancy_counters[occ_id] += 1

                cv2.rectangle(frame,
                              (x1, y1), (x2, y2), color, 2)

                if label == 'motorcycle' and occ_id is not None:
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

                if speed > 0:
                    cv2.putText(frame,
                                f"{speed}km/h",
                                (x1, y2 + 14),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.38, (255, 255, 255), 1)

            except Exception:
                continue

    frame = draw_dashboard(
        frame, counters, occupancy_counters,
        frame_num, total_f, args.mode
    )

    frame_time = (time.time() - frame_start) * 1000
    frame_times.append(frame_time)

    out_writer.write(frame)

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
out_writer.release()
cv2.destroyAllWindows()

# ════════════════════════════════
# SAVE CSV REPORT
# ════════════════════════════════

save_csv_report(
    counters, occupancy_counters,
    tracked_objects, OUTPUT_CSV
)

# ════════════════════════════════
# SAVE DETECTION LOG
# ════════════════════════════════

save_detection_log(detection_records, OUTPUT_LOG)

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
all_labels = ['car', 'motorcycle', 'bus', 'truck',
              'rickshaw', 'loading_van', 'van']
for label in all_labels:
    t = counters['towards'].get(label, 0)
    a = counters['away'].get(label, 0)
    if t + a > 0:
        print(f"   {label:<12} : {t+a:>4} "
              f"[T:{t} A:{a}]")
print(f"\nMOTORCYCLE OCCUPANCY")
print(f"   1 Person   : {occupancy_counters[0]:>4}")
print(f"   2 Persons  : {occupancy_counters[1]:>4}")
print(f"   3 Persons  : {occupancy_counters[2]:>4}")
print(f"\nOutput video           : {OUTPUT_VIDEO}")
print(f"CSV report             : {OUTPUT_CSV}")
print(f"Detection log          : {OUTPUT_LOG}")
print("="*55)
