"""Face tracker with Hungarian (optimal) assignment and embedding re-ID.

Maintains active ``TrackedFace`` objects across video frames using:
  1. **Hungarian algorithm** (scipy) for optimal IOU-based assignment.
  2. **Recently-lost buffer** with embedding similarity for re-identifying
     faces that reappear after brief occlusion.

This prevents track fragmentation (t_001→t_002→t_003 for the same person).
"""

import logging
import threading
from collections import deque
from datetime import datetime
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from core.types import BBox, Detection, TrackedFace
from config import TRACKER_MAX_LOST_FRAMES, TRACKER_IOU_THRESHOLD

logger = logging.getLogger(__name__)

# How many recently-lost tracks to remember for embedding re-ID.
_MAX_RECENTLY_LOST = 15
# Minimum cosine similarity to re-identify a lost face by embedding.
_EMBEDDING_REID_THRESHOLD = 0.45


class FaceTracker:
    """Multi-face tracker with optimal assignment and embedding re-ID.

    On *detection frames* call :meth:`update` with the new detections.
    On *non-detection frames* call :meth:`update` with ``None`` to carry
    existing tracks forward (zero cost).

    All public methods are thread-safe.
    """

    def __init__(
        self,
        max_lost_frames: int = TRACKER_MAX_LOST_FRAMES,
        iou_threshold: float = TRACKER_IOU_THRESHOLD,
    ) -> None:
        self._max_lost_frames = max_lost_frames
        self._iou_threshold = iou_threshold
        self._lock = threading.Lock()

        self._tracks: dict[str, _TrackState] = {}
        self._next_id: int = 1

        # Buffer of recently-lost tracks for embedding-based re-identification.
        # Stores (person_id, person_name, embedding, match_score, lost_time).
        self._recently_lost: deque[_LostFaceRecord] = deque(
            maxlen=_MAX_RECENTLY_LOST
        )

    # ── public API ────────────────────────────────────────────────

    def update(
        self, detections: Optional[list[Detection]]
    ) -> tuple[list[TrackedFace], list[TrackedFace], list[TrackedFace]]:
        """Process one frame of detections and return updated tracks.

        Returns:
            A 3-tuple of ``(active, new, lost)``.
        """
        now = datetime.now()

        with self._lock:
            new_tracks: list[TrackedFace] = []
            lost_tracks: list[TrackedFace] = []

            if detections:
                new_tracks, lost_tracks = self._match_and_update(detections, now)
            else:
                lost_tracks = self._age_tracks()

            # Archive lost tracks that had a known identity (not unknowns).
            for face in lost_tracks:
                if face.embedding is not None and face.person_id is not None:
                    self._recently_lost.append(_LostFaceRecord(
                        person_id=face.person_id,
                        person_name=face.person_name,
                        embedding=face.embedding.copy(),
                        match_score=face.match_score,
                        lost_time=now,
                        last_bbox_center=face.bbox.center,
                    ))

            # Only return faces that were recently detected (not stale ghosts).
            # Tracks that haven't been seen for >15 frames are kept alive
            # for re-ID purposes but hidden from the HUD to prevent
            # ghost circles during fast movement.
            active = [
                ts.face for ts in self._tracks.values()
                if ts.frames_since_seen <= 15
            ]

        return active, new_tracks, lost_tracks

    def get_active(self) -> list[TrackedFace]:
        """Return a snapshot of all active tracks."""
        with self._lock:
            return [ts.face for ts in self._tracks.values()]

    def reset(self) -> None:
        """Clear all tracks and lost buffer."""
        with self._lock:
            self._tracks.clear()
            self._next_id = 1
            self._recently_lost.clear()
        logger.info("Tracker reset")

    # ── internal ──────────────────────────────────────────────────

    def _match_and_update(
        self, detections: list[Detection], now: datetime
    ) -> tuple[list[TrackedFace], list[TrackedFace]]:
        """Match detections to existing tracks using Hungarian algorithm.

        Must hold ``_lock``.
        """
        new_tracks: list[TrackedFace] = []

        track_ids = list(self._tracks.keys())
        n_tracks = len(track_ids)
        n_dets = len(detections)

        matched_track_ids: set[str] = set()
        matched_det_indices: set[int] = set()

        if n_tracks > 0 and n_dets > 0:
            # Build IOU cost matrix.  Hungarian minimises cost, so use
            # (1 - IOU) as the cost.  Entries below threshold get a high
            # cost so they are never matched.
            cost_matrix = np.ones((n_tracks, n_dets), dtype=np.float32)
            for ti, tid in enumerate(track_ids):
                for di, det in enumerate(detections):
                    iou = self._tracks[tid].face.bbox.iou(det.bbox)
                    if iou >= self._iou_threshold:
                        cost_matrix[ti, di] = 1.0 - iou

            # Solve optimal assignment.
            row_indices, col_indices = linear_sum_assignment(cost_matrix)

            for ti, di in zip(row_indices, col_indices):
                iou = 1.0 - cost_matrix[ti, di]
                if iou < self._iou_threshold:
                    continue  # This pair was forced by padding; skip.

                tid = track_ids[ti]
                det = detections[di]
                self._update_track(tid, det, now)

                matched_track_ids.add(tid)
                matched_det_indices.add(int(di))

        # Create new tracks for unmatched detections.
        for di, det in enumerate(detections):
            if di not in matched_det_indices:
                face = self._create_track(det, now)
                # Try to recover identity from recently-lost buffer.
                self._try_reidentify_from_lost(face, det)
                new_tracks.append(face)

        # Age unmatched existing tracks and collect lost ones.
        lost_tracks: list[TrackedFace] = []
        for tid in track_ids:
            if tid not in matched_track_ids:
                ts = self._tracks[tid]
                ts.frames_since_seen += 1
                if ts.frames_since_seen > self._max_lost_frames:
                    lost_tracks.append(ts.face)
                    del self._tracks[tid]

        return new_tracks, lost_tracks

    def _try_reidentify_from_lost(
        self, face: TrackedFace, det: Detection
    ) -> None:
        """Check if a new track matches a recently-lost face by embedding.

        If the detection carries an embedding and it closely matches a
        recently-lost face's embedding, transfer the person identity to
        the new track.  This prevents track ID fragmentation for the same
        person who briefly left the frame.
        """
        embedding = det.embedding
        if embedding is None or len(self._recently_lost) == 0:
            return

        now = datetime.now()
        best_score = _EMBEDDING_REID_THRESHOLD
        best_record: Optional[_LostFaceRecord] = None

        for record in self._recently_lost:
            if record.embedding is None:
                continue
            # Time-based eviction: reject entries older than 30 seconds.
            age = (now - record.lost_time).total_seconds()
            if age > 30.0:
                continue
            score = float(np.dot(embedding, record.embedding))
            # Spatial proximity bonus: if new face is near the lost face's
            # last position, boost the score by 0.1.
            if det.bbox is not None and record.last_bbox_center != (0, 0):
                cx, cy = det.bbox.center
                lx, ly = record.last_bbox_center
                dist = ((cx - lx) ** 2 + (cy - ly) ** 2) ** 0.5
                if dist < 200:
                    score += 0.1 * (1.0 - dist / 200.0)
            if score > best_score:
                best_score = score
                best_record = record

        if best_record is not None:
            face.person_id = best_record.person_id
            face.person_name = best_record.person_name
            face.match_score = best_score
            face.is_new = False
            face.embedding = embedding
            logger.info(
                "Track %s re-identified as '%s' from lost buffer (score=%.3f)",
                face.track_id,
                best_record.person_name or "unknown",
                best_score,
            )

    def _age_tracks(self) -> list[TrackedFace]:
        """Increment lost counters for all tracks (no detections this frame).

        Returns a list of tracks that were removed.  Must hold ``_lock``.
        """
        lost: list[TrackedFace] = []
        to_remove: list[str] = []

        for tid, ts in self._tracks.items():
            ts.frames_since_seen += 1
            if ts.frames_since_seen > self._max_lost_frames:
                lost.append(ts.face)
                to_remove.append(tid)

        for tid in to_remove:
            del self._tracks[tid]

        return lost

    def _create_track(self, det: Detection, now: datetime) -> TrackedFace:
        """Create a new TrackedFace and register it.  Must hold ``_lock``."""
        tid = f"t_{self._next_id:03d}"
        self._next_id += 1

        face = TrackedFace(
            track_id=tid,
            bbox=det.bbox,
            confidence=det.confidence,
            first_seen=now,
            last_seen=now,
            frame_count=1,
            is_new=True,
        )

        self._tracks[tid] = _TrackState(face=face, frames_since_seen=0)
        logger.debug("New track %s at %s", tid, det.bbox)
        return face

    def _update_track(self, tid: str, det: Detection, now: datetime) -> None:
        """Update an existing track with a new detection.  Must hold ``_lock``."""
        ts = self._tracks[tid]
        face = ts.face

        face.bbox = det.bbox
        face.confidence = det.confidence
        face.last_seen = now
        face.frame_count += 1
        face.is_new = False

        ts.frames_since_seen = 0


class _TrackState:
    """Internal bookkeeping for a tracked face."""

    __slots__ = ("face", "frames_since_seen")

    def __init__(self, face: TrackedFace, frames_since_seen: int = 0) -> None:
        self.face = face
        self.frames_since_seen = frames_since_seen


class _LostFaceRecord:
    """Snapshot of a lost track for embedding re-identification."""

    __slots__ = ("person_id", "person_name", "embedding", "match_score", "lost_time", "last_bbox_center")

    def __init__(
        self,
        person_id: Optional[int],
        person_name: Optional[str],
        embedding: Optional[np.ndarray],
        match_score: float,
        lost_time: datetime,
        last_bbox_center: tuple[int, int] = (0, 0),
    ) -> None:
        self.person_id = person_id
        self.person_name = person_name
        self.embedding = embedding
        self.match_score = match_score
        self.lost_time = lost_time
        self.last_bbox_center = last_bbox_center
