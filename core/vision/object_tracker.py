"""Persistent object tracker with label voting and bbox smoothing.

Assigns stable track IDs to YOLO detections across frames using IOU
matching. Prevents label flickering by maintaining a rolling vote of the
last N labels seen for each tracked region and displaying the majority
label.
"""

import time
from collections import Counter

from config import OBJECT_LABEL_VOTE_WINDOW as _LABEL_VOTE_WINDOW
from config import OBJECT_MIN_CONSECUTIVE
from core.types import BBox, ObjectDetection

# IOU threshold for matching a new detection to an existing object track.
_OBJ_IOU_THRESHOLD = 0.25

# How many YOLO cycles an object track survives without a match.
_OBJ_MAX_LOST_CYCLES = 15

# Exponential moving average factor for bbox smoothing (0=no smoothing, 1=snap).
_BBOX_SMOOTH_ALPHA = 0.5


class _ObjectTrack:
    """State for a single tracked object."""

    __slots__ = (
        "track_id",
        "bbox",
        "confidence",
        "label",
        "source_label",
        "_label_history",
        "_consecutive",
        "_lost_cycles",
        "_last_update",
        "_first_seen",
        "_label_locked",
    )

    def __init__(self, track_id: int, det: ObjectDetection, now: float) -> None:
        self.track_id = track_id
        self.bbox = det.bbox
        self.confidence = det.confidence
        self.label = det.label
        self.source_label = det.source_label or det.label
        self._label_history: list[str] = [det.source_label or det.label]
        self._consecutive = 1
        self._lost_cycles = 0
        self._last_update = now
        self._first_seen = now
        self._label_locked = False

    def update(self, det: ObjectDetection, now: float) -> None:
        """Update this track with a new YOLO detection."""
        a = _BBOX_SMOOTH_ALPHA
        self.bbox = BBox(
            x1=int(self.bbox.x1 * (1 - a) + det.bbox.x1 * a),
            y1=int(self.bbox.y1 * (1 - a) + det.bbox.y1 * a),
            x2=int(self.bbox.x2 * (1 - a) + det.bbox.x2 * a),
            y2=int(self.bbox.y2 * (1 - a) + det.bbox.y2 * a),
        )
        self.confidence = det.confidence
        self.source_label = det.source_label or det.label

        if not self._label_locked:
            self._label_history.append(self.source_label)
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
        self._lost_cycles += 1

    @property
    def is_expired(self) -> bool:
        return self._lost_cycles > _OBJ_MAX_LOST_CYCLES

    @property
    def is_stable(self) -> bool:
        return self._consecutive >= OBJECT_MIN_CONSECUTIVE

    @property
    def duration_s(self) -> float:
        return time.monotonic() - self._first_seen


class ObjectTracker:
    """Tracks YOLO detections across frames with label stability."""

    def __init__(self) -> None:
        self._tracks: list[_ObjectTrack] = []
        self._next_id = 1
        self._label_overrides: dict[str, str] = {}

    def set_label_override(
        self,
        yolo_label: str,
        custom_label: str,
        track_id: str | None = None,
    ) -> None:
        """Set a session-level label override for a class or live track."""
        canonical = yolo_label.lower().strip()
        if track_id:
            for track in self._tracks:
                if f"obj_{track.track_id:03d}" == track_id:
                    track.label = custom_label
                    track._label_locked = True
                    if canonical == track.source_label.lower():
                        self._label_overrides[canonical] = custom_label
                    return

        self._label_overrides[canonical] = custom_label
        for track in self._tracks:
            if track.source_label.lower() == canonical:
                track.label = custom_label
                track._label_locked = True

    def has_stable_tracks(self) -> bool:
        return any(track.is_stable and not track.is_expired for track in self._tracks)

    def update(self, detections: list[ObjectDetection]) -> list[ObjectDetection]:
        """Process one batch of YOLO detections and return stable objects."""
        now = time.monotonic()

        matched_track_indices: set[int] = set()
        matched_det_indices: set[int] = set()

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

        for di, det in enumerate(detections):
            if di not in matched_det_indices:
                self._tracks.append(_ObjectTrack(self._next_id, det, now))
                self._next_id += 1

        for ti, track in enumerate(self._tracks):
            if ti not in matched_track_indices:
                track.age()
        self._tracks = [track for track in self._tracks if not track.is_expired]

        results: list[ObjectDetection] = []
        for track in self._tracks:
            if not track.is_stable:
                continue

            key = track.source_label.lower()
            display_label = self._label_overrides.get(key, track.label)
            dur = track.duration_s
            if dur > 5:
                mins = int(dur) // 60
                secs = int(dur) % 60
                if mins > 0:
                    display_label = f"{display_label} ({mins}m {secs}s)"
                else:
                    display_label = f"{display_label} ({secs}s)"

            results.append(
                ObjectDetection(
                    label=display_label,
                    confidence=track.confidence,
                    bbox=track.bbox,
                    track_id=f"obj_{track.track_id:03d}",
                    source_label=track.source_label,
                )
            )

        return results
