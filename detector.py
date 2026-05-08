"""
detector.py — YOLO-based Person Detection Module
=================================================
Uses a pre-trained YOLOv8 model (via the `ultralytics` library) to detect
people in video frames.  Only the "person" class (COCO class-id 0) is kept.
"""

from ultralytics import YOLO
import cv2
import numpy as np


class PersonDetector:
    """Wraps a YOLOv8 model and exposes a simple detect() API."""

    # COCO class index for "person"
    PERSON_CLASS_ID = 0

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.40):
        """
        Parameters
        ----------
        model_path : str
            Path or name of the YOLOv8 weights file.
            'yolov8n.pt' (nano) is the fastest — good for laptops.
        confidence : float
            Minimum confidence score to keep a detection (0-1).
        """
        # Load the YOLOv8 model (downloads automatically on first run)
        self.model = YOLO(model_path)
        self.confidence = confidence

    def detect(self, frame: np.ndarray):
        """
        Run person detection on a single BGR frame.

        Returns
        -------
        boxes : list[tuple[int, int, int, int]]
            Each element is (x1, y1, x2, y2) — top-left & bottom-right corners.
        confidences : list[float]
            Confidence score for each detection.
        """
        # Run inference (verbose=False silences per-frame logs)
        results = self.model(frame, conf=self.confidence, verbose=False)

        boxes = []
        confidences = []

        # results is a list; we only pass one image so take index 0
        for result in results:
            for box in result.boxes:
                # Filter: keep only "person" detections
                class_id = int(box.cls[0])
                if class_id != self.PERSON_CLASS_ID:
                    continue

                # Extract bounding-box coordinates (xyxy format)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                boxes.append((x1, y1, x2, y2))
                confidences.append(conf)

        return boxes, confidences

    def draw_boxes(self, frame: np.ndarray, boxes, confidences):
        """
        Draw bounding boxes and confidence labels on the frame (in-place).

        Parameters
        ----------
        frame : np.ndarray
            The BGR image to annotate.
        boxes : list of (x1, y1, x2, y2)
        confidences : list of float
        """
        for (x1, y1, x2, y2), conf in zip(boxes, confidences):
            # Green rectangle around each person
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Label with confidence
            label = f"Person {conf:.0%}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            # Draw a filled background for the text so it's readable
            cv2.rectangle(
                frame,
                (x1, y1 - label_size[1] - 6),
                (x1 + label_size[0], y1),
                (0, 255, 0),
                cv2.FILLED,
            )
            cv2.putText(
                frame, label, (x1, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
            )

        return frame
