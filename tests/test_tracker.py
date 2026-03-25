"""Unit tests for FaceTracker — Hungarian assignment, track loss, embedding re-ID."""

import numpy as np
import pytest

from core.face.tracker import FaceTracker
from core.types import BBox, Detection


def _det(x1, y1, x2, y2, conf=0.9, emb=None):
    return Detection(bbox=BBox(x1, y1, x2, y2), confidence=conf, embedding=emb)


def _random_emb():
    e = np.random.randn(512).astype(np.float32)
    return e / np.linalg.norm(e)


class TestHungarianAssignment:
    def test_two_faces_tracked(self):
        t = FaceTracker(iou_threshold=0.4)
        active, new, _ = t.update([_det(100, 100, 200, 200), _det(300, 100, 400, 200)])
        assert len(new) == 2
        ids = {f.track_id for f in new}

        # Move both slightly
        active, new2, _ = t.update([_det(110, 105, 210, 205), _det(310, 105, 410, 205)])
        assert len(new2) == 0
        assert {f.track_id for f in active} == ids

    def test_no_swap_with_crossing_faces(self):
        t = FaceTracker(iou_threshold=0.3)
        _, new, _ = t.update([_det(100, 100, 200, 200), _det(300, 100, 400, 200)])
        id_left, id_right = new[0].track_id, new[1].track_id

        # Faces move toward each other
        t.update([_det(150, 100, 250, 200), _det(250, 100, 350, 200)])
        active, _, _ = t.update([_det(180, 100, 280, 200), _det(220, 100, 320, 200)])
        assert len(active) == 2


class TestTrackLoss:
    def test_track_survives_max_lost(self):
        t = FaceTracker(max_lost_frames=5, iou_threshold=0.4)
        t.update([_det(100, 100, 200, 200)])

        # 5 frames with no detection = still alive
        for _ in range(5):
            active, _, lost = t.update(None)
            assert len(lost) == 0
        assert len(active) == 1

        # 6th frame = lost
        active, _, lost = t.update(None)
        assert len(lost) == 1
        assert len(active) == 0

    def test_track_refreshed_on_detection(self):
        t = FaceTracker(max_lost_frames=3, iou_threshold=0.3)
        t.update([_det(100, 100, 200, 200)])
        t.update(None)
        t.update(None)
        # Re-detected before loss
        active, _, lost = t.update([_det(105, 105, 205, 205)])
        assert len(lost) == 0
        assert len(active) == 1


class TestEmbeddingReID:
    def test_reidentify_from_lost_buffer(self):
        t = FaceTracker(max_lost_frames=2, iou_threshold=0.4)
        emb = _random_emb()

        _, new, _ = t.update([_det(100, 100, 200, 200, emb=emb)])
        face = new[0]
        face.person_id = 1
        face.person_name = "Tobias"
        face.embedding = emb.copy()
        face.match_score = 0.8

        # Lose the track
        for _ in range(4):
            t.update(None)
        assert len(t._tracks) == 0
        assert len(t._recently_lost) == 1

        # Reappear at different position with same embedding
        _, new2, _ = t.update([_det(300, 200, 400, 300, emb=emb)])
        assert len(new2) == 1
        assert new2[0].person_name == "Tobias"
        assert new2[0].is_known

    def test_no_false_reidentify(self):
        t = FaceTracker(max_lost_frames=2, iou_threshold=0.4)
        emb_a = _random_emb()
        emb_b = _random_emb()

        _, new, _ = t.update([_det(100, 100, 200, 200, emb=emb_a)])
        new[0].person_id = 1
        new[0].person_name = "Alice"
        new[0].embedding = emb_a
        new[0].match_score = 0.9

        for _ in range(4):
            t.update(None)

        _, new2, _ = t.update([_det(300, 100, 400, 200, emb=emb_b)])
        assert new2[0].person_name is None  # Different embedding, no re-ID
