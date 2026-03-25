"""Unit tests for FacePipeline — detection interval, auto-learn, embedding fallback."""

import numpy as np
import pytest
from unittest.mock import MagicMock

from core.face.pipeline import FacePipeline
from core.face.matcher import FaceMatcher
from core.face.tracker import FaceTracker
from core.face.encoder import FaceEncoder
from core.types import BBox, Detection


def _random_emb():
    e = np.random.randn(512).astype(np.float32)
    return e / np.linalg.norm(e)


def _mock_detector(detections):
    d = MagicMock()
    d.app = None
    d.detect.return_value = detections
    return d


class TestDetectionInterval:
    def test_detection_runs_on_correct_frames(self):
        det = _mock_detector([])
        p = FacePipeline(detect_interval=5, detector=det,
                         tracker=FaceTracker(), matcher=FaceMatcher())
        p._app_shared = True
        p._repo = None
        p._session_embedding_counts = {}

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        for _ in range(10):
            p.process_frame(frame)

        # detect_interval=5, condition is frame_count%5==1
        # Frames 1,6 are detection frames = 2 calls
        assert det.detect.call_count == 2


class TestEmbeddingFallback:
    def test_embedding_captured_from_detector(self):
        emb = _random_emb()
        det = _mock_detector([
            Detection(bbox=BBox(100, 100, 200, 200), confidence=0.9,
                      landmarks=np.random.randn(5, 2).astype(np.float32),
                      embedding=emb.copy())
        ])
        matcher = FaceMatcher(threshold=0.3)
        p = FacePipeline(detect_interval=2, detector=det,
                         tracker=FaceTracker(), matcher=matcher)
        p._app_shared = True
        p._repo = None
        p._session_embedding_counts = {}

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        faces = p.process_frame(frame)
        assert len(faces) == 1
        assert faces[0].embedding is not None


class TestAutoLearnQualityGate:
    def test_low_quality_rejected(self):
        matcher = FaceMatcher()
        p = FacePipeline.__new__(FacePipeline)
        p.matcher = matcher
        p._repo = None
        p._session_embedding_counts = {}

        emb = _random_emb()
        # Quality 0.5 < gate 0.7 → rejected
        p._auto_learn_embedding(1, "Test", emb, quality=0.5)
        assert matcher.size == 0

    def test_high_quality_accepted(self):
        matcher = FaceMatcher()
        p = FacePipeline.__new__(FacePipeline)
        p.matcher = matcher
        p._repo = None
        p._session_embedding_counts = {}

        emb = _random_emb()
        p._auto_learn_embedding(1, "Test", emb, quality=0.85)
        assert matcher.size == 1


class TestImmediateReID:
    def test_new_track_identified_on_first_frame(self):
        emb = _random_emb()
        matcher = FaceMatcher(threshold=0.3)
        matcher.add_embedding(1, "Tobias", emb, quality=0.9)

        det = _mock_detector([
            Detection(bbox=BBox(100, 100, 200, 200), confidence=0.95,
                      landmarks=np.random.randn(5, 2).astype(np.float32),
                      embedding=emb.copy())
        ])
        p = FacePipeline(detect_interval=2, detector=det,
                         matcher=matcher, tracker=FaceTracker())
        p._app_shared = True
        p._repo = None
        p._session_embedding_counts = {}

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        faces = p.process_frame(frame)
        assert len(faces) == 1
        assert faces[0].is_known
        assert faces[0].person_name == "Tobias"
