"""
main.py — Hybrid Crowd Detection & Density Estimation System
=============================================================
Entry point.  Reads frames from a webcam or video file, runs YOLOv8
person detection, draws bounding boxes, overlays a density heatmap,
counts people, and triggers alerts when the crowd exceeds a threshold.

Usage
-----
    python main.py                     # webcam (default)
    python main.py --source video.mp4  # video file
    python main.py --threshold 5       # custom alert threshold
    python main.py --no-heatmap        # disable heatmap overlay

Keyboard Controls (while the window is open)
---------------------------------------------
    q / ESC   — Quit
    +  (=)    — Increase alert threshold by 1
    -         — Decrease alert threshold by 1
    h         — Toggle heatmap overlay on/off
    s         — Save a manual screenshot
"""

import argparse
import sys
import time

import cv2

# Local modules
from detector import PersonDetector
from alert import AlertSystem
from utils import (
    generate_heatmap,
    overlay_heatmap,
    draw_count,
    draw_fps,
    draw_threshold_info,
    log_count,
    close_log,
    save_screenshot,
)


# ──────────────────────────────────────────────
#  Argument Parser
# ──────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Hybrid Crowd Detection and Density Estimation System"
    )
    parser.add_argument(
        "--source", type=str, default="0",
        help="Video source: webcam index (0, 1, …) or path to a video file."
    )
    parser.add_argument(
        "--threshold", type=int, default=10,
        help="Crowd count that triggers the alert (default: 10)."
    )
    parser.add_argument(
        "--confidence", type=float, default=0.40,
        help="Minimum YOLO confidence to keep a detection (0–1, default: 0.40)."
    )
    parser.add_argument(
        "--model", type=str, default="yolov8n.pt",
        help="YOLOv8 model weights (default: yolov8n.pt — nano, fastest)."
    )
    parser.add_argument(
        "--no-heatmap", action="store_true",
        help="Disable the density heatmap overlay."
    )
    return parser.parse_args()


# ──────────────────────────────────────────────
#  Open Video Source
# ──────────────────────────────────────────────

def open_video_source(source: str):
    """
    Open a webcam (by index) or a video file.
    Returns a cv2.VideoCapture object or exits on failure.
    """
    # If the source string is a digit, treat it as a webcam index
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
        source_label = f"Webcam {source}"
    else:
        cap = cv2.VideoCapture(source)
        source_label = source

    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source_label}")
        print("  • If using a webcam, make sure it is connected.")
        print("  • If using a video file, check the file path.")
        sys.exit(1)

    print(f"[INFO] Opened video source: {source_label}")
    return cap, source_label


# ──────────────────────────────────────────────
#  Main Loop
# ──────────────────────────────────────────────

def main():
    args = parse_args()

    # --- Initialise components ---
    print("[INFO] Loading YOLOv8 model… (first run downloads weights automatically)")
    detector = PersonDetector(model_path=args.model, confidence=args.confidence)
    alert_system = AlertSystem(threshold=args.threshold)
    cap, source_label = open_video_source(args.source)

    show_heatmap = not args.no_heatmap  # toggle with 'h' key
    frame_number = 0
    prev_time = time.time()

    print("[INFO] Starting detection loop. Press 'q' or ESC to quit.")
    print(f"[INFO] Alert threshold: {alert_system.threshold}  (use +/- keys to adjust)")

    while True:
        ret, frame = cap.read()
        if not ret:
            # End of video file or camera error
            print("[INFO] End of video stream.")
            break

        frame_number += 1

        # --- 1. Detect people ---
        boxes, confidences = detector.detect(frame)
        count = len(boxes)

        # --- 2. Draw bounding boxes ---
        detector.draw_boxes(frame, boxes, confidences)

        # --- 3. Density heatmap ---
        if show_heatmap and count > 0:
            heatmap = generate_heatmap(frame, boxes)
            frame = overlay_heatmap(frame, heatmap, alpha=0.35)

        # --- 4. Overlays: count, FPS, threshold ---
        draw_count(frame, count)

        current_time = time.time()
        fps = 1.0 / max(current_time - prev_time, 1e-6)
        prev_time = current_time
        draw_fps(frame, fps)

        draw_threshold_info(frame, alert_system.threshold)

        # --- 5. Alert system ---
        alert_system.draw_alert(frame, count)
        alert_system.trigger_console_alert(count)

        # Auto-screenshot on alert (once per cooldown cycle)
        if alert_system.check(count):
            # Reuse the cooldown logic — save only when console alert fires
            # (already rate-limited inside trigger_console_alert)
            if time.time() - alert_system._last_alert_time < 0.1:
                path = save_screenshot(frame, label="crowd_alert")
                print(f"[SCREENSHOT] Saved → {path}")

        # --- 6. Log crowd count (every 10 frames to keep file small) ---
        if frame_number % 10 == 0:
            log_count(frame_number, count)

        # --- 7. Display ---
        cv2.imshow("Crowd Detection System", frame)

        # --- 8. Keyboard input ---
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):           # q or ESC → quit
            break
        elif key in (ord("+"), ord("=")):    # + → raise threshold
            alert_system.increase_threshold()
        elif key == ord("-"):                # - → lower threshold
            alert_system.decrease_threshold()
        elif key == ord("h"):                # h → toggle heatmap
            show_heatmap = not show_heatmap
            state = "ON" if show_heatmap else "OFF"
            print(f"[INFO] Heatmap: {state}")
        elif key == ord("s"):                # s → manual screenshot
            path = save_screenshot(frame, label="manual")
            print(f"[SCREENSHOT] Saved → {path}")

    # --- Cleanup ---
    cap.release()
    cv2.destroyAllWindows()
    close_log()
    print("[INFO] System shut down cleanly.")


if __name__ == "__main__":
    main()
