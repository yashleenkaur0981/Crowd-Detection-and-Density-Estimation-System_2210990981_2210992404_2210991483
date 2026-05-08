"""
alert.py — Smart Alert System
==============================
Fires visual + console warnings when crowd count exceeds a threshold.
Optionally plays a system beep sound.
"""

import cv2
import numpy as np
import time

# Try to import winsound for audible alerts on Windows
try:
    import winsound
    _HAS_WINSOUND = True
except ImportError:
    _HAS_WINSOUND = False


class AlertSystem:
    """
    Manages crowd-density alerts with a configurable threshold
    and a cooldown so the alert doesn't fire every single frame.
    """

    def __init__(self, threshold: int = 10, cooldown_seconds: float = 5.0):
        """
        Parameters
        ----------
        threshold : int
            Number of people that triggers the alert.
        cooldown_seconds : float
            Minimum seconds between consecutive audible alerts.
        """
        self.threshold = threshold
        self.cooldown = cooldown_seconds
        self._last_alert_time = 0.0

    # ── Threshold adjustment (keyboard controls) ──

    def increase_threshold(self, step: int = 1):
        self.threshold = max(1, self.threshold + step)
        print(f"[ALERT] Threshold increased to {self.threshold}")

    def decrease_threshold(self, step: int = 1):
        self.threshold = max(1, self.threshold - step)
        print(f"[ALERT] Threshold decreased to {self.threshold}")

    # ── Core check ──

    def check(self, count: int) -> bool:
        """Return True if the crowd count meets or exceeds the threshold."""
        return count >= self.threshold

    # ── Visual overlay ──

    def draw_alert(self, frame: np.ndarray, count: int):
        """
        If the crowd count is above threshold, draw a flashing red banner
        and the warning text on the frame.
        """
        if not self.check(count):
            return frame

        # Semi-transparent red banner at the top
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 45), (frame.shape[1], 95), (0, 0, 200), cv2.FILLED)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Warning text
        msg = f"!! HIGH CROWD DENSITY DETECTED ({count} people) !!"
        cv2.putText(
            frame, msg, (10, 80),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
        )
        return frame

    # ── Console + Sound alert ──

    def trigger_console_alert(self, count: int):
        """
        Print a warning to the console and optionally play a beep.
        Respects the cooldown timer to avoid spamming.
        """
        if not self.check(count):
            return

        now = time.time()
        if now - self._last_alert_time < self.cooldown:
            return  # still in cooldown

        self._last_alert_time = now
        print(f"\n{'='*50}")
        print(f"  ⚠  HIGH CROWD DENSITY DETECTED: {count} people")
        print(f"  Threshold: {self.threshold}")
        print(f"{'='*50}\n")

        # Audible beep on Windows
        if _HAS_WINSOUND:
            try:
                winsound.Beep(1000, 300)  # 1 kHz for 300 ms
            except Exception:
                pass  # no audio device — silently skip
