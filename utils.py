"""
utils.py — Helper / Utility Functions
======================================
Provides:
  • Density heatmap generation (lightweight, bounding-box-based)
  • Crowd-count overlay rendering
  • CSV logging for crowd counts over time
  • Screenshot saving
"""

import os
import csv
import cv2
import numpy as np
from datetime import datetime

# ──────────────────────────────────────────────
#  Density Heatmap
# ──────────────────────────────────────────────

def generate_heatmap(frame: np.ndarray, boxes, intensity: int = 40):
    """
    Build a lightweight density heatmap based on detected bounding boxes.

    For each detected person the centre of the bounding box is used to add
    a Gaussian-like blob to an accumulator.  Overlapping blobs naturally
    create hotter regions — a simple but effective density proxy.

    Parameters
    ----------
    frame : np.ndarray
        The original BGR frame (used only for size).
    boxes : list of (x1, y1, x2, y2)
        Bounding boxes of detected people.
    intensity : int
        Base intensity of each blob (higher = brighter heatmap).

    Returns
    -------
    heatmap_overlay : np.ndarray
        A BGR image the same size as *frame* with the coloured heatmap.
    """
    h, w = frame.shape[:2]
    heat = np.zeros((h, w), dtype=np.float32)

    for (x1, y1, x2, y2) in boxes:
        # Centre of each bounding box
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # Radius proportional to bounding-box size (bigger box → bigger blob)
        radius = max((x2 - x1), (y2 - y1)) // 2

        # Draw a filled circle on the heatmap accumulator
        cv2.circle(heat, (cx, cy), radius, intensity, thickness=-1)

    # Smooth the raw blobs so the heatmap looks natural
    heat = cv2.GaussianBlur(heat, (99, 99), 0)

    # Normalise to 0-255 and apply a colour map
    if heat.max() > 0:
        heat = (heat / heat.max() * 255).astype(np.uint8)
    else:
        heat = heat.astype(np.uint8)

    heatmap_colour = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    return heatmap_colour


def overlay_heatmap(frame: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4):
    """
    Blend the heatmap on top of the original frame.

    Parameters
    ----------
    alpha : float
        Opacity of the heatmap (0 = invisible, 1 = opaque).
    """
    return cv2.addWeighted(heatmap, alpha, frame, 1 - alpha, 0)


# ──────────────────────────────────────────────
#  On-Screen Overlays
# ──────────────────────────────────────────────

def draw_count(frame: np.ndarray, count: int):
    """Draw the current person count in the top-left corner."""
    text = f"People Count: {count}"
    cv2.putText(
        frame, text, (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2,
    )
    return frame


def draw_fps(frame: np.ndarray, fps: float):
    """Draw FPS in the top-right area."""
    text = f"FPS: {fps:.1f}"
    cv2.putText(
        frame, text, (frame.shape[1] - 160, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2,
    )
    return frame


def draw_threshold_info(frame: np.ndarray, threshold: int):
    """Show the current alert threshold at the bottom."""
    text = f"Alert Threshold: {threshold}  [+/-] to adjust"
    cv2.putText(
        frame, text, (10, frame.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1,
    )
    return frame


# ──────────────────────────────────────────────
#  Logging
# ──────────────────────────────────────────────

LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

_log_path = os.path.join(LOG_DIR, f"crowd_log_{datetime.now():%Y%m%d_%H%M%S}.csv")
_log_file = None
_log_writer = None


def _ensure_log():
    """Lazily open the CSV log file and write the header row."""
    global _log_file, _log_writer
    if _log_file is None:
        _log_file = open(_log_path, "w", newline="")
        _log_writer = csv.writer(_log_file)
        _log_writer.writerow(["timestamp", "frame_number", "person_count"])


def log_count(frame_number: int, count: int):
    """Append one row to the CSV log."""
    _ensure_log()
    _log_writer.writerow([datetime.now().isoformat(), frame_number, count])
    _log_file.flush()


def close_log():
    """Flush and close the CSV log file."""
    global _log_file
    if _log_file is not None:
        _log_file.close()
        _log_file = None


# ──────────────────────────────────────────────
#  Screenshots
# ──────────────────────────────────────────────

SCREENSHOT_DIR = os.path.join(os.path.dirname(__file__), "screenshots")
os.makedirs(SCREENSHOT_DIR, exist_ok=True)


def save_screenshot(frame: np.ndarray, label: str = "alert"):
    """
    Save the current frame as a timestamped PNG in the screenshots/ folder.
    Returns the file path.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{label}_{ts}.png"
    path = os.path.join(SCREENSHOT_DIR, filename)
    cv2.imwrite(path, frame)
    return path
