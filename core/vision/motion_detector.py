"""Frame-differencing motion detection.

Compares consecutive BGR frames to detect significant motion regions.
Lightweight and runs locally with no external model dependencies.
"""

import logging
from typing import Optional

import cv2
import numpy as np

from config import MOTION_THRESHOLD
from core.types import BBox, MotionEvent

logger = logging.getLogger(__name__)

# Ignore contours smaller than this pixel area to reduce noise.
_MIN_CONTOUR_AREA: int = 500

# Gaussian blur kernel size (must be odd).
_BLUR_KERNEL: tuple[int, int] = (9, 9)


class MotionDetector:
    """Detects significant motion between consecutive frames.

    Uses Gaussian blur + absolute difference + binary threshold to
    identify changed regions, then returns a :class:`MotionEvent` for
    the largest region that exceeds the minimum area.
    """

    def __init__(self, threshold: float = MOTION_THRESHOLD) -> None:
        self._threshold = threshold
        self._prev_gray: Optional[np.ndarray] = None

    # ── public API ────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> Optional[MotionEvent]:
        """Compare *frame* to the previous frame, return a MotionEvent if
        significant motion is detected.

        Args:
            frame: HxWx3 uint8 BGR image (OpenCV convention).

        Returns:
            A :class:`MotionEvent` with the bounding box and magnitude
            of the largest moving region, or ``None`` if motion is below
            the threshold.
        """
        if frame is None or frame.size == 0:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, _BLUR_KERNEL, 0)

        # First frame — nothing to compare against yet.
        if self._prev_gray is None:
            self._prev_gray = gray
            return None

        # Absolute difference → binary mask.
        delta = cv2.absdiff(self._prev_gray, gray)
        self._prev_gray = gray

        _, thresh = cv2.threshold(
            delta, int(self._threshold), 255, cv2.THRESH_BINARY
        )

        # Find contours in the thresholded image.
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None

        # Keep only contours large enough to be meaningful.
        significant = [c for c in contours if cv2.contourArea(c) >= _MIN_CONTOUR_AREA]
        if not significant:
            return None

        # Build a bounding box around the largest contour.
        largest = max(significant, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)

        # Magnitude = ratio of changed pixels to total pixels (0.0–1.0).
        total_pixels = thresh.shape[0] * thresh.shape[1]
        changed_pixels = int(cv2.countNonZero(thresh))
        magnitude = changed_pixels / total_pixels if total_pixels > 0 else 0.0

        return MotionEvent(
            region=BBox(x1=x, y1=y, x2=x + w, y2=y + h),
            magnitude=magnitude,
        )

    def reset(self) -> None:
        """Discard the stored previous frame."""
        self._prev_gray = None
