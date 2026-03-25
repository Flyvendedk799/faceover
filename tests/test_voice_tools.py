"""Regression tests for safer voice tool behavior."""

import asyncio
import json

from core.types import BBox, ObjectDetection, SceneState
from core.voice.tools import ToolExecutor


class _Repo:
    def __init__(self):
        self.saved = []
        self.corrections = []

    def save_known_object(self, yolo_label, custom_name, notes=""):
        self.saved.append((yolo_label, custom_name, notes))
        return 7

    def save_correction(self, yolo_label, custom_name, context=""):
        self.corrections.append((yolo_label, custom_name, context))

    def lookup_by_name(self, name):
        return None


class _SceneAnalyzer:
    async def analyze(self, frame, question):
        return "The bedding on the right side of the image."


def _scene():
    return SceneState(
        objects=[
            ObjectDetection(
                label="bed",
                source_label="bed",
                confidence=0.9,
                bbox=BBox(350, 120, 620, 420),
                track_id="obj_001",
            ),
            ObjectDetection(
                label="bottle",
                source_label="bottle",
                confidence=0.8,
                bbox=BBox(80, 120, 180, 320),
                track_id="obj_002",
            ),
        ]
    )


def test_save_object_rejects_ambiguous_name():
    repo = _Repo()
    tool = ToolExecutor(
        repository=repo,
        get_scene=_scene,
        get_frame=lambda: None,
    )
    result = json.loads(tool._handle_save_object("bottle", "the bedding on the right side"))
    assert "error" in result
    assert repo.saved == []


def test_save_object_prefers_live_tracked_label_over_model_guess():
    repo = _Repo()
    overrides = []
    tool = ToolExecutor(
        repository=repo,
        get_scene=lambda: SceneState(
            objects=[
                ObjectDetection(
                    label="cup",
                    source_label="cup",
                    confidence=0.92,
                    bbox=BBox(120, 120, 220, 320),
                    track_id="obj_123",
                )
            ]
        ),
        get_frame=lambda: None,
    )
    tool._on_label_override = lambda *args: overrides.append(args)
    result = json.loads(
        tool._handle_save_object("bottle", "Coca-Cola can")
    )
    assert result["success"] is True
    assert result["saved_label"] == "cup"
    assert result["track_id"] == "obj_123"
    assert repo.saved == [("cup", "Coca-Cola can", "")]
    assert overrides == [("cup", "Coca-Cola can", "obj_123")]


def test_highlight_object_prefers_matching_track():
    calls = []
    tool = ToolExecutor(
        repository=_Repo(),
        get_scene=_scene,
        get_frame=lambda: None,
        on_highlight=lambda label, region, color: calls.append((label, region, color)),
    )
    result = json.loads(tool._handle_highlight_object("Bed", region="right", color="blue"))
    assert result["success"] is True
    assert calls
    assert calls[0][1].startswith("bbox:")


def test_async_describe_scene_does_not_persist_label_override():
    repo = _Repo()
    overrides = []
    tool = ToolExecutor(
        repository=repo,
        get_scene=_scene,
        scene_analyzer=_SceneAnalyzer(),
        get_frame=lambda: b"fake-frame",
    )
    tool._on_label_override = lambda *args: overrides.append(args)
    result = json.loads(asyncio.run(tool._describe_scene_async_impl("Where is the bed?")))
    assert "description" in result
    assert overrides == []
    assert repo.corrections == []


def test_identify_object_prefers_focused_track():
    tool = ToolExecutor(
        repository=_Repo(),
        get_scene=lambda: SceneState(
            objects=[
                ObjectDetection(
                    label="cup",
                    display_label="Coca-Cola can",
                    source_label="cup",
                    confidence=0.74,
                    bbox=BBox(100, 100, 180, 260),
                    track_id="obj_100",
                ),
                ObjectDetection(
                    label="bottle",
                    source_label="bottle",
                    confidence=0.67,
                    bbox=BBox(280, 100, 350, 280),
                    track_id="obj_200",
                    is_focus=True,
                    focus_score=0.9,
                    identity_status="candidate",
                ),
            ]
        ),
        get_frame=lambda: None,
    )
    result = json.loads(tool._handle_identify_object())
    assert result["track_id"] == "obj_200"
    assert result["is_focus"] is True
    assert result["identity_status"] == "candidate"
