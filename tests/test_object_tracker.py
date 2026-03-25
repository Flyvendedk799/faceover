"""Unit tests for ObjectTracker — label voting, bbox smoothing, session overrides."""

import pytest

from core.types import BBox, ObjectDetection
from core.vision.object_tracker import ObjectTracker


def _obj(label, conf=0.7, x1=100, y1=200, x2=200, y2=350):
    return ObjectDetection(label=label, confidence=conf, bbox=BBox(x1, y1, x2, y2))


class TestLabelStability:
    def test_min_consecutive_required(self):
        t = ObjectTracker()
        assert t.update([_obj("bottle")]) == []  # 1st cycle
        assert t.update([_obj("bottle", x1=102)]) == []  # 2nd cycle
        result = t.update([_obj("bottle", x1=104)])  # 3rd cycle
        assert len(result) == 1
        assert result[0].label == "bottle"

    def test_label_voting_suppresses_flicker(self):
        t = ObjectTracker()
        # Build up: bottle x3 → stable
        t.update([_obj("bottle")])
        t.update([_obj("bottle", x1=102)])
        t.update([_obj("bottle", x1=104)])

        # Flicker to cup → label stays bottle (bottle has majority)
        result = t.update([_obj("cup", x1=106)])
        assert len(result) == 1
        assert result[0].label == "bottle"  # majority wins

    def test_label_switches_on_strong_majority(self):
        t = ObjectTracker()
        t.update([_obj("cup")])
        t.update([_obj("cup", x1=102)])
        t.update([_obj("cup", x1=104)])
        # Now cup x3. Switch to bottle x4 more rounds to get majority.
        for i in range(4):
            t.update([_obj("bottle", x1=106 + i * 2)])
        result = t.update([_obj("bottle", x1=114)])
        assert result[0].label == "bottle"


class TestBboxSmoothing:
    def test_bbox_is_smoothed(self):
        t = ObjectTracker()
        t.update([_obj("bottle", x1=100, x2=200)])
        t.update([_obj("bottle", x1=100, x2=200)])
        t.update([_obj("bottle", x1=100, x2=200)])  # now stable

        # Jump position
        result = t.update([_obj("bottle", x1=200, x2=300)])
        assert len(result) == 1
        # Bbox should be smoothed — not snapped to 200
        assert result[0].bbox.x1 < 200  # EMA pulls back toward old position


class TestSessionLabelOverride:
    def test_override_replaces_label(self):
        t = ObjectTracker()
        t.set_label_override("bottle", "Pepsi Can")

        t.update([_obj("bottle")])
        t.update([_obj("bottle", x1=102)])
        result = t.update([_obj("bottle", x1=104)])
        assert len(result) == 1
        assert result[0].label == "Pepsi Can"

    def test_override_persists(self):
        t = ObjectTracker()
        t.set_label_override("cup", "My Mug")

        for i in range(5):
            t.update([_obj("cup", x1=100 + i * 2)])
        result = t.update([_obj("cup", x1=110)])
        assert result[0].label == "My Mug"

    def test_track_specific_override_only_updates_target_track(self):
        t = ObjectTracker()
        # Build two stable tracks.
        for i in range(3):
            t.update([
                _obj("bottle", x1=100 + i * 2, x2=180 + i * 2),
                _obj("cup", x1=300 + i * 2, x2=380 + i * 2),
            ])
        result = t.update([
            _obj("bottle", x1=106, x2=186),
            _obj("cup", x1=306, x2=386),
        ])
        bottle_track = next(obj.track_id for obj in result if obj.source_label == "bottle")
        t.set_label_override("bottle", "Pepsi Can", track_id=bottle_track)
        result = t.update([
            _obj("bottle", x1=108, x2=188),
            _obj("cup", x1=308, x2=388),
        ])
        labels = {obj.source_label: obj.label for obj in result}
        assert labels["bottle"] == "Pepsi Can"
        assert labels["cup"] == "cup"


class TestObjectExpiry:
    def test_object_expires_after_no_detection(self):
        t = ObjectTracker()
        t.update([_obj("bottle")])
        t.update([_obj("bottle", x1=102)])
        t.update([_obj("bottle", x1=104)])  # stable

        # No detections for many cycles (must exceed _OBJ_MAX_LOST_CYCLES=15)
        for _ in range(20):
            result = t.update([])
        assert len(result) == 0  # expired


class TestFocusBehavior:
    def test_centered_object_becomes_focus(self):
        t = ObjectTracker()
        for i in range(3):
            t.update([
                _obj("cup", x1=250 + i, y1=150, x2=360 + i, y2=320),
                _obj("chair", x1=20, y1=120, x2=150, y2=340),
            ])
        result = t.update([
            _obj("cup", x1=254, y1=150, x2=364, y2=320),
            _obj("chair", x1=20, y1=120, x2=150, y2=340),
        ])
        focused = next(obj for obj in result if obj.is_focus)
        assert focused.source_label == "cup"
        assert focused.track_id == t.get_focus_track_id()

    def test_boost_track_changes_focus(self):
        t = ObjectTracker()
        for i in range(3):
            t.update([
                _obj("cup", x1=250 + i, y1=150, x2=360 + i, y2=320),
                _obj("bottle", x1=410, y1=150, x2=520, y2=330),
            ])
        result = t.update([
            _obj("cup", x1=255, y1=150, x2=365, y2=320),
            _obj("bottle", x1=410, y1=150, x2=520, y2=330),
        ])
        bottle_track = next(obj.track_id for obj in result if obj.source_label == "bottle")
        t.boost_track(bottle_track, amount=0.8)
        result = t.update([
            _obj("cup", x1=257, y1=150, x2=367, y2=320),
            _obj("bottle", x1=412, y1=150, x2=522, y2=330),
        ])
        focused = next(obj for obj in result if obj.is_focus)
        assert focused.track_id == bottle_track
