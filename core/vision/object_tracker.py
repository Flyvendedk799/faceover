"""Persistent object tracker with label voting and bbox smoothing.

Assigns stable track IDs to YOLO detections across frames using IOU
matching.  Prevents label flickering by maintaining a rolling vote of
the last N labels seen for each tracked region and displaying the
majority label.
"""

import time
from collections import Counter
from typing import Optional

from core.types import BBox, ObjectDetection
from config import OBJECT_MIN_CONSECUTIVE

# IOU threshold for matching a new detection to an existing object track.
_OBJ_IOU_THRESHOLD = 0.25

# How many YOLO cycles an object track survives without a match.
_OBJ_MAX_LOST_CYCLES = 15

# How many recent labels to keep for majority voting.
from config import OBJECT_LABEL_VOTE_WINDOW as _LABEL_VOTE_WINDOW

# Exponential moving average factor for bbox smoothing (0=no smoothing, 1=snap).
_BBOX_SMOOTH_ALPHA = 0.5


class _ObjectTrack:
    """State for a single tracked object."""

    __slots__ = (
        "track_id", "bbox", "confidence", "label",
        "_label_history", "_consecutive", "_lost_cycles", "_last_update",
        "_first_seen", "_label_locked",
    )

    def __init__(self, track_id: int, det: ObjectDetection, now: float) -> None:
        self.track_id = track_id
        self.bbox = det.bbox
        self.confidence = det.confidence
        self.label = det.label
        self._label_history: list[str] = [det.label]
        self._consecutive = 1
        self._lost_cycles = 0
        self._last_update = now
        self._first_seen = now
        self._label_locked = False  # True if user/AI explicitly named this object

    def update(self, det: ObjectDetection, now: float) -> None:
        """Update this track with a new YOLO detection."""
        # Smooth the bounding box with EMA.
        a = _BBOX_SMOOTH_ALPHA
        self.bbox = BBox(
            x1=int(self.bbox.x1 * (1 - a) + det.bbox.x1 * a),
            y1=int(self.bbox.y1 * (1 - a) + det.bbox.y1 * a),
            x2=int(self.bbox.x2 * (1 - a) + det.bbox.x2 * a),
            y2=int(self.bbox.y2 * (1 - a) + det.bbox.y2 * a),
        )
        self.confidence = det.confidence

        # Label voting: skip if the label was explicitly set by user/AI.
        if not self._label_locked:
            self._label_history.append(det.label)
            if len(self._label_history) > _LABEL_VOTE_WINDOW:
                self._label_history = self._label_history[-_LABEL_VOTE_WINDOW:]
            counts = Counter(self._label_history)
            top_label, top_count = counts.most_common(1)[0]
            if top_count > len(self._label_history) // 2:
                self.label = top_label

        self._consecutive += 1
        self._lost_cycles = 0
        self._last_update = now

    def age(self) -> None:
        """Mark this track as not seen in the current YOLO cycle."""
        self._lost_cycles += 1

    @property
    def is_expired(self) -> bool:
        return self._lost_cycles > _OBJ_MAX_LOST_CYCLES

    @property
    def is_stable(self) -> bool:
        """True if the object has been seen in enough consecutive cycles."""
        return self._consecutive >= OBJECT_MIN_CONSECUTIVE

    @property
    def duration_s(self) -> float:
        """How long this object has been tracked (seconds)."""
        import time as _t
        return _t.monotonic() - self._first_seen

    def to_detection(self) -> ObjectDetection:
        """Convert back to a raw ObjectDetection (no duration suffix)."""
        return ObjectDetection(
            label=self.label,
            confidence=self.confidence,
            bbox=self.bbox,
        )


class ObjectTracker:
    """Tracks YOLO detections across frames with label stability.

    Call :meth:`update` with each batch of YOLO detections.  Returns
    a list of stable ``ObjectDetection`` objects with smoothed bboxes
    and majority-voted labels.
    """

    def __init__(self) -> None:
        self._tracks: list[_ObjectTrack] = []
        self._next_id = 1
        # Session-level label overrides (from GPT-4o Vision).
        # Maps YOLO label (lowercase) → custom label.
        self._label_overrides: dict[str, str] = {}
        # The most recent custom label — applied to ANY unmatched object
        # as a "best guess" when YOLO gets the class wrong.
        self._last_override_label: str = ""

    def set_label_override(self, yolo_label: str, custom_label: str) -> None:
        """Set a persistent session-level label override.

        Overrides the label AND locks the track so label voting can't
        revert it. Also sets the override for whatever YOLO class the
        track was actually detected as (handles misclassification).
        """
        self._label_overrides[yolo_label.lower()] = custom_label
        self._last_override_label = custom_label

        # Directly patch any active track with this YOLO class.
        patched = False
        for track in self._tracks:
            if track.label.lower() == yolo_label.lower():
                track.label = custom_label
                track._label_locked = True
                patched = True
        # If no track matched by class, patch the largest tracked object
        # AND also record the override for its ACTUAL YOLO class.
        if not patched and self._tracks:
            largest = max(
                self._tracks,
                key=lambda t: t.bbox.width * t.bbox.height,
            )
            # Record override for the ACTUAL YOLO class this track had.
            actual_yolo = largest._label_history[-1] if largest._label_history else largest.label
            self._label_overrides[actual_yolo.lower()] = custom_label
            largest.label = custom_label
            largest._label_locked = True

    def update(self, detections: list[ObjectDetection]) -> list[ObjectDetection]:
        """Process one batch of YOLO detections and return stable objects.

        Returns only objects that have been tracked for at least
        OBJECT_MIN_CONSECUTIVE cycles with smoothed bboxes and
        majority-voted labels.
        """
        now = time.monotonic()

        # Match detections to existing tracks by IOU.
        matched_track_indices: set[int] = set()
        matched_det_indices: set[int] = set()

        # Build matches (greedy, by best IOU).
        if self._tracks and detections:
            for di, det in enumerate(detections):
                best_ti = -1
                best_iou = _OBJ_IOU_THRESHOLD
                for ti, track in enumerate(self._tracks):
                    if ti in matched_track_indices:
                        continue
                    iou = track.bbox.iou(det.bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_ti = ti
                if best_ti >= 0:
                    self._tracks[best_ti].update(det, now)
                    matched_track_indices.add(best_ti)
                    matched_det_indices.add(di)

        # Create new tracks for unmatched detections.
        for di, det in enumerate(detections):
            if di not in matched_det_indices:
                self._tracks.append(
                    _ObjectTrack(self._next_id, det, now)
                )
                self._next_id += 1

        # Age unmatched tracks and prune expired ones.
        for ti, track in enumerate(self._tracks):
            if ti not in matched_track_indices:
                track.age()
        self._tracks = [t for t in self._tracks if not t.is_expired]

        # Return stable tracks as ObjectDetection objects.
        results: list[ObjectDetection] = []
        for track in self._tracks:
            if track.is_stable:
                # Apply label override on the RAW label (before duration suffix).
                raw_label = track.label
                key = raw_label.lower()
                if key in self._label_overrides:
                    display_label = self._label_overrides[key]
                else:
                    display_label = raw_label
                    # Check if ANY override value matches this label —
                    # handles the case where the class was already overridden
                    # in a previous track cycle.
                    for ov_key, ov_val in self._label_overrides.items():
                        if ov_val.lower() == key:
                            display_label = ov_val
                            break

                # Append duration suffix.
                dur = track.duration_s
                if dur > 5:
                    mins = int(dur) // 60
                    secs = int(dur) % 60
                    if mins > 0:
                        display_label = f"{display_label} ({mins}m {secs}s)"
                    else:
                        display_label = f"{display_label} ({secs}s)"

                results.append(ObjectDetection(
                    label=display_label,
                    confidence=track.confidence,
                    bbox=track.bbox,
                ))

        return results
