"""Persistent object tracker with hybrid association and identity state."""

from __future__ import annotations

import math
import time
from collections import Counter

from config import OBJECT_LABEL_VOTE_WINDOW as _LABEL_VOTE_WINDOW
from config import OBJECT_MIN_CONSECUTIVE
from core.types import BBox, ObjectDetection

_MATCH_THRESHOLD = 0.30
_OBJ_MAX_LOST_CYCLES = 18
_BBOX_SMOOTH_ALPHA = 0.45
_FOCUS_BOOST_DECAY = 0.85


class _ObjectTrack:
    """Internal tracking state for one visible object identity."""

    __slots__ = (
        "track_id",
        "bbox",
        "confidence",
        "class_id",
        "label",
        "source_label",
        "display_label",
        "identity_status",
        "persistence_scope",
        "last_confirmed_name",
        "focus_score",
        "is_focus",
        "_label_history",
        "_consecutive",
        "_lost_cycles",
        "_first_seen",
        "_last_update",
        "_label_locked",
        "_last_center",
        "_interaction_boost",
    )

    def __init__(self, track_id: int, det: ObjectDetection, now: float) -> None:
        self.track_id = track_id
        self.bbox = det.bbox
        self.confidence = det.confidence
        self.class_id = det.class_id
        self.label = det.label
        self.source_label = det.source_label or det.label
        self.display_label = det.display_label or det.label
        self.identity_status = det.identity_status or "generic"
        self.persistence_scope = det.persistence_scope or "ephemeral"
        self.last_confirmed_name = det.last_confirmed_name
        self.focus_score = det.focus_score
        self.is_focus = False
        self._label_history: list[str] = [self.source_label]
        self._consecutive = 1
        self._lost_cycles = 0
        self._first_seen = now
        self._last_update = now
        self._label_locked = False
        self._last_center = det.bbox.center
        self._interaction_boost = 0.0

    def update(self, det: ObjectDetection, now: float) -> None:
        """Update track state from a new detection."""
        a = _BBOX_SMOOTH_ALPHA
        self.bbox = BBox(
            x1=int(self.bbox.x1 * (1 - a) + det.bbox.x1 * a),
            y1=int(self.bbox.y1 * (1 - a) + det.bbox.y1 * a),
            x2=int(self.bbox.x2 * (1 - a) + det.bbox.x2 * a),
            y2=int(self.bbox.y2 * (1 - a) + det.bbox.y2 * a),
        )
        self.confidence = det.confidence
        self.class_id = det.class_id
        self.source_label = det.source_label or det.label

        if not self._label_locked:
            self._label_history.append(self.source_label)
            if len(self._label_history) > _LABEL_VOTE_WINDOW:
                self._label_history = self._label_history[-_LABEL_VOTE_WINDOW:]
            counts = Counter(self._label_history)
            top_label, top_count = counts.most_common(1)[0]
            if top_count >= max(2, len(self._label_history) // 2):
                self.label = top_label
                self.display_label = top_label

        self._consecutive += 1
        self._lost_cycles = 0
        self._last_update = now
        self._last_center = self.bbox.center
        self._interaction_boost *= _FOCUS_BOOST_DECAY

    def age(self) -> None:
        self._lost_cycles += 1
        self._interaction_boost *= _FOCUS_BOOST_DECAY

    @property
    def is_expired(self) -> bool:
        return self._lost_cycles > _OBJ_MAX_LOST_CYCLES

    @property
    def is_stable(self) -> bool:
        return self._consecutive >= OBJECT_MIN_CONSECUTIVE

    @property
    def duration_s(self) -> float:
        return time.monotonic() - self._first_seen

    def boost(self, amount: float = 0.25) -> None:
        self._interaction_boost = min(1.0, self._interaction_boost + amount)


class ObjectTracker:
    """Tracks YOLO detections across frames with identity and focus state."""

    def __init__(self) -> None:
        self._tracks: list[_ObjectTrack] = []
        self._next_id = 1
        self._label_overrides: dict[str, str] = {}
        self._focus_track_id: str | None = None

    def set_label_override(
        self,
        yolo_label: str,
        custom_label: str,
        track_id: str | None = None,
        persistence_scope: str = "session",
    ) -> None:
        """Set a label override for a class or a specific live track."""
        canonical = yolo_label.lower().strip()
        if track_id:
            for track in self._tracks:
                if f"obj_{track.track_id:03d}" == track_id:
                    track.label = custom_label
                    track.display_label = custom_label
                    track.identity_status = "confirmed"
                    track.persistence_scope = persistence_scope
                    track.last_confirmed_name = custom_label
                    track._label_locked = True
                    track.boost(0.35)
                    if canonical == track.source_label.lower():
                        self._label_overrides[canonical] = custom_label
                    self._focus_track_id = track_id
                    return

        self._label_overrides[canonical] = custom_label
        for track in self._tracks:
            if track.source_label.lower() == canonical:
                track.label = custom_label
                track.display_label = custom_label
                track.identity_status = "confirmed"
                track.persistence_scope = persistence_scope
                track.last_confirmed_name = custom_label
                track._label_locked = True

    def boost_track(self, track_id: str, amount: float = 0.25) -> None:
        """Temporarily boost a track so it becomes the assistant focus."""
        for track in self._tracks:
            if f"obj_{track.track_id:03d}" == track_id:
                track.boost(amount)
                self._focus_track_id = track_id
                return

    def has_stable_tracks(self) -> bool:
        return any(track.is_stable and not track.is_expired for track in self._tracks)

    def get_focus_track_id(self) -> str | None:
        return self._focus_track_id

    def update(self, detections: list[ObjectDetection]) -> list[ObjectDetection]:
        """Process one batch of detections and return stable object identities."""
        now = time.monotonic()
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        scored_pairs: list[tuple[float, int, int]] = []
        for di, det in enumerate(detections):
            for ti, track in enumerate(self._tracks):
                score = self._match_score(track, det)
                if score >= _MATCH_THRESHOLD:
                    scored_pairs.append((score, ti, di))
        scored_pairs.sort(reverse=True)

        for _, ti, di in scored_pairs:
            if ti in matched_tracks or di in matched_dets:
                continue
            self._tracks[ti].update(detections[di], now)
            matched_tracks.add(ti)
            matched_dets.add(di)

        for di, det in enumerate(detections):
            if di not in matched_dets:
                self._tracks.append(_ObjectTrack(self._next_id, det, now))
                self._next_id += 1

        for ti, track in enumerate(self._tracks):
            if ti not in matched_tracks:
                track.age()
        self._tracks = [track for track in self._tracks if not track.is_expired]

        stable_tracks = [track for track in self._tracks if track.is_stable]
        for track in stable_tracks:
            track.focus_score = self._compute_focus_score(track)

        if stable_tracks:
            focused = max(stable_tracks, key=lambda track: track.focus_score)
            self._focus_track_id = f"obj_{focused.track_id:03d}"
        else:
            self._focus_track_id = None

        results: list[ObjectDetection] = []
        for track in stable_tracks:
            track_id = f"obj_{track.track_id:03d}"
            track.is_focus = track_id == self._focus_track_id
            key = track.source_label.lower()
            display_label = self._label_overrides.get(key, track.display_label)

            results.append(
                ObjectDetection(
                    label=display_label,
                    display_label=display_label,
                    confidence=track.confidence,
                    bbox=track.bbox,
                    class_id=track.class_id,
                    track_id=track_id,
                    source_label=track.source_label,
                    identity_status=track.identity_status,
                    focus_score=track.focus_score,
                    persistence_scope=track.persistence_scope,
                    last_confirmed_name=track.last_confirmed_name,
                    is_focus=track.is_focus,
                )
            )

        return results

    def _match_score(self, track: _ObjectTrack, det: ObjectDetection) -> float:
        """Score how well a detection matches an existing track."""
        iou = track.bbox.iou(det.bbox)
        if iou <= 0.01:
            return 0.0

        class_match = 1.0 if track.source_label == (det.source_label or det.label) else 0.0
        size_similarity = self._size_similarity(track.bbox, det.bbox)
        motion_similarity = self._motion_similarity(track.bbox.center, det.bbox.center)
        center_bias = self._center_bias(det.bbox.center)

        return (
            0.52 * iou
            + 0.18 * class_match
            + 0.12 * size_similarity
            + 0.10 * motion_similarity
            + 0.08 * center_bias
        )

    @staticmethod
    def _size_similarity(a: BBox, b: BBox) -> float:
        area_a = max(1, a.area)
        area_b = max(1, b.area)
        ratio = min(area_a, area_b) / max(area_a, area_b)
        return max(0.0, min(1.0, ratio))

    @staticmethod
    def _motion_similarity(a: tuple[int, int], b: tuple[int, int]) -> float:
        dx = a[0] - b[0]
        dy = a[1] - b[1]
        dist = math.sqrt(dx * dx + dy * dy)
        return max(0.0, 1.0 - dist / 240.0)

    @staticmethod
    def _center_bias(center: tuple[int, int], frame_w: int = 640, frame_h: int = 480) -> float:
        cx, cy = center
        nx = abs((cx / max(1, frame_w)) - 0.5)
        ny = abs((cy / max(1, frame_h)) - 0.5)
        return max(0.0, 1.0 - ((nx * 1.35) + (ny * 1.15)))

    def _compute_focus_score(self, track: _ObjectTrack) -> float:
        center_bias = self._center_bias(track.bbox.center)
        area_bias = min(1.0, track.bbox.area / 65000.0)
        confidence = track.confidence
        named_bonus = 0.15 if track.identity_status == "confirmed" else 0.0
        return max(
            0.0,
            min(
                1.0,
                0.42 * confidence
                + 0.26 * center_bias
                + 0.12 * area_bias
                + 0.20 * track._interaction_boost
                + named_bonus,
            ),
        )
