"""Hybrid vision system for FaceVoice.

Combines local YOLOv8 object detection, frame-differencing motion detection,
and on-demand GPT-4o Vision scene analysis.
"""

from core.vision.object_detector import ObjectDetector
from core.vision.motion_detector import MotionDetector
from core.vision.scene_analyzer import SceneAnalyzer

__all__ = ["ObjectDetector", "MotionDetector", "SceneAnalyzer"]
