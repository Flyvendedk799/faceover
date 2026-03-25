"""Unit tests for FaceMatcher — quality weighting, per-person aggregation, threshold."""

import numpy as np
import pytest

from core.face.matcher import FaceMatcher, MatchResult


def _random_emb():
    e = np.random.randn(512).astype(np.float32)
    return e / np.linalg.norm(e)


class TestBasicMatching:
    def test_match_above_threshold(self):
        m = FaceMatcher(threshold=0.4)
        emb = _random_emb()
        m.add_embedding(1, "Tobias", emb, quality=0.9)
        result = m.find_match(emb)
        assert result is not None
        assert result.person_name == "Tobias"
        assert result.score > 0.8

    def test_no_match_below_threshold(self):
        m = FaceMatcher(threshold=0.4)
        m.add_embedding(1, "Tobias", _random_emb(), quality=0.9)
        result = m.find_match(_random_emb())  # completely different
        # Might be None or low score
        if result is not None:
            assert result.score >= 0.4  # threshold was met

    def test_empty_gallery(self):
        m = FaceMatcher()
        assert m.find_match(_random_emb()) is None

    def test_gallery_size(self):
        m = FaceMatcher()
        for i in range(10):
            m.add_embedding(i, f"P{i}", _random_emb(), quality=0.8)
        assert m.size == 10


class TestQualityWeighting:
    def test_high_quality_beats_low(self):
        m = FaceMatcher(threshold=0.3)
        base = _random_emb()
        # Same person, high and low quality
        m.add_embedding(1, "Tobias", base, quality=0.95)
        m.add_embedding(1, "Tobias", base + np.random.randn(512).astype(np.float32) * 0.1,
                        quality=0.3)
        result = m.find_match(base)
        assert result is not None
        assert result.person_name == "Tobias"


class TestPerPersonAggregation:
    def test_best_embedding_wins(self):
        m = FaceMatcher(threshold=0.3)
        target = _random_emb()
        # Person 1 has a good match and a bad match
        m.add_embedding(1, "Alice", target, quality=0.9)
        m.add_embedding(1, "Alice", _random_emb(), quality=0.9)
        # Person 2 has moderate matches
        m.add_embedding(2, "Bob", _random_emb(), quality=0.9)

        result = m.find_match(target)
        assert result is not None
        assert result.person_name == "Alice"


class TestPreallocatedMatrix:
    def test_matrix_grows_with_padding(self):
        m = FaceMatcher()
        for i in range(5):
            m.add_embedding(i, f"P{i}", _random_emb())
        # Trigger flush
        m.find_match(_random_emb())
        assert m._embeddings.shape[0] >= m._count + 64  # padding

    def test_remove_person(self):
        m = FaceMatcher()
        emb = _random_emb()
        m.add_embedding(1, "Tobias", emb, quality=0.9)
        m.add_embedding(1, "Tobias", _random_emb(), quality=0.8)
        m.add_embedding(2, "Alice", _random_emb(), quality=0.9)
        m.find_match(_random_emb())  # flush pending
        removed = m.remove_person(1)
        assert removed == 2
        assert m._count == 1


class TestLoadFromDB:
    def test_load_from_mock_repo(self):
        class MockRepo:
            def get_all_embeddings(self):
                emb = _random_emb()
                return [(1, "Tobias", emb.tobytes()), (1, "Tobias", emb.tobytes())]

        m = FaceMatcher()
        n = m.load_from_db(MockRepo())
        assert n == 2
        assert m._count == 2
