"""Overlay drawing for face bounding boxes and status information.

Renders tracked-face annotations and a status bar onto BGR video frames
using OpenCV drawing primitives.  Designed for a clean, modern look with
pill-shaped labels and semi-transparent backgrounds.
"""

from typing import List

import cv2
import numpy as np

from config import (
    BOX_COLOR_KNOWN,
    BOX_COLOR_UNKNOWN,
    BOX_THICKNESS,
    LABEL_COLOR,
    LABEL_FONT_SCALE,
)
from core.types import TrackedFace

# ── Drawing constants ────────────────────────────────────────────

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_LABEL_PADDING_X = 8
_LABEL_PADDING_Y = 6
_LABEL_BG_COLOR = (30, 30, 30)  # Near-black pill background
_LABEL_BG_ALPHA = 0.75
_STATUS_BAR_HEIGHT = 32
_STATUS_BAR_BG = (20, 20, 20)
_STATUS_BAR_TEXT_COLOR = (200, 200, 200)
_STATUS_FONT_SCALE = 0.5
_CORNER_RADIUS = 6


def draw_overlays(
    frame: np.ndarray,
    faces: List[TrackedFace],
    voice_connected: bool = False,
    fps: float = 0.0,
) -> np.ndarray:
    """Draw face annotations and a status bar onto a BGR frame.

    The frame is modified **in place** and also returned for convenience.

    Args:
        frame: HxWx3 uint8 BGR image.
        faces: Currently tracked faces to annotate.
        voice_connected: Whether the voice/AI backend is connected.
        fps: Current processing FPS for the status bar.

    Returns:
        The same *frame* array with overlays drawn.
    """
    for face in faces:
        _draw_face_box(frame, face)
        _draw_face_label(frame, face)

    _draw_status_bar(frame, len(faces), voice_connected, fps)
    return frame


# ── Face box ─────────────────────────────────────────────────────


def _draw_face_box(frame: np.ndarray, face: TrackedFace) -> None:
    """Draw a bounding-box rectangle around a face."""
    color = BOX_COLOR_KNOWN if face.is_known else BOX_COLOR_UNKNOWN
    pt1 = (face.bbox.x1, face.bbox.y1)
    pt2 = (face.bbox.x2, face.bbox.y2)
    cv2.rectangle(frame, pt1, pt2, color, BOX_THICKNESS)

    # Small corner accents for a modern look.
    corner_len = max(10, min(face.bbox.width, face.bbox.height) // 5)
    thickness = BOX_THICKNESS + 1
    _draw_corner_accents(frame, pt1, pt2, color, corner_len, thickness)


def _draw_corner_accents(
    frame: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    length: int,
    thickness: int,
) -> None:
    """Draw short accent lines at each corner of the bounding box."""
    x1, y1 = pt1
    x2, y2 = pt2

    # Top-left
    cv2.line(frame, (x1, y1), (x1 + length, y1), color, thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + length), color, thickness)
    # Top-right
    cv2.line(frame, (x2, y1), (x2 - length, y1), color, thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + length), color, thickness)
    # Bottom-left
    cv2.line(frame, (x1, y2), (x1 + length, y2), color, thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - length), color, thickness)
    # Bottom-right
    cv2.line(frame, (x2, y2), (x2 - length, y2), color, thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - length), color, thickness)


# ── Face label ───────────────────────────────────────────────────


def _draw_face_label(frame: np.ndarray, face: TrackedFace) -> None:
    """Draw a name/status label above the face bounding box."""
    if face.is_known:
        confidence_pct = int(face.match_score * 100)
        label = f"{face.person_name}  {confidence_pct}%"
    else:
        secs = face.seconds_visible
        label = f"Unknown  {secs:.0f}s"

    color = BOX_COLOR_KNOWN if face.is_known else BOX_COLOR_UNKNOWN

    # Measure text extents.
    (text_w, text_h), baseline = cv2.getTextSize(
        label, _FONT, LABEL_FONT_SCALE, 1
    )

    # Position the pill above the bounding box, clamped to frame bounds.
    frame_h, frame_w = frame.shape[:2]
    pill_w = text_w + 2 * _LABEL_PADDING_X
    pill_h = text_h + 2 * _LABEL_PADDING_Y + baseline

    # Center the pill horizontally on the bounding box.
    pill_x = face.bbox.x1 + (face.bbox.width - pill_w) // 2
    pill_x = max(0, min(pill_x, frame_w - pill_w))
    pill_y = face.bbox.y1 - pill_h - 4
    pill_y = max(0, pill_y)

    # Draw semi-transparent rounded pill background.
    _draw_pill(frame, pill_x, pill_y, pill_w, pill_h, _LABEL_BG_COLOR, _LABEL_BG_ALPHA)

    # Draw a thin color accent line at the bottom of the pill.
    accent_y = pill_y + pill_h - 2
    cv2.line(
        frame,
        (pill_x + 4, accent_y),
        (pill_x + pill_w - 4, accent_y),
        color,
        2,
    )

    # Draw the text.
    text_x = pill_x + _LABEL_PADDING_X
    text_y = pill_y + _LABEL_PADDING_Y + text_h
    cv2.putText(
        frame, label, (text_x, text_y), _FONT, LABEL_FONT_SCALE, LABEL_COLOR, 1, cv2.LINE_AA
    )


def _draw_pill(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    """Draw a semi-transparent rounded rectangle (pill) on the frame."""
    frame_h, frame_w = frame.shape[:2]

    # Clamp region to frame boundaries.
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(frame_w, x + w)
    y2 = min(frame_h, y + h)

    if x2 <= x1 or y2 <= y1:
        return

    # Create the pill on a temporary overlay and blend.
    overlay = frame[y1:y2, x1:x2].copy()
    cv2.rectangle(overlay, (0, 0), (x2 - x1, y2 - y1), color, cv2.FILLED)
    cv2.addWeighted(overlay, alpha, frame[y1:y2, x1:x2], 1 - alpha, 0, frame[y1:y2, x1:x2])


# ── Status bar ───────────────────────────────────────────────────


def _draw_status_bar(
    frame: np.ndarray,
    face_count: int,
    voice_connected: bool,
    fps: float,
) -> None:
    """Draw a semi-transparent status bar at the bottom of the frame."""
    frame_h, frame_w = frame.shape[:2]

    bar_y = frame_h - _STATUS_BAR_HEIGHT
    overlay = frame[bar_y:frame_h, :].copy()
    cv2.rectangle(overlay, (0, 0), (frame_w, _STATUS_BAR_HEIGHT), _STATUS_BAR_BG, cv2.FILLED)
    cv2.addWeighted(overlay, 0.8, frame[bar_y:frame_h, :], 0.2, 0, frame[bar_y:frame_h, :])

    # Face count.
    face_text = f"Faces: {face_count}"
    text_y = bar_y + _STATUS_BAR_HEIGHT - 10

    cv2.putText(
        frame, face_text, (12, text_y),
        _FONT, _STATUS_FONT_SCALE, _STATUS_BAR_TEXT_COLOR, 1, cv2.LINE_AA,
    )

    # Voice status indicator (dot + text).
    voice_text = "Voice: ON" if voice_connected else "Voice: OFF"
    voice_color = (0, 200, 100) if voice_connected else (100, 100, 100)

    # Dot.
    dot_x = 140
    dot_y = text_y - 5
    cv2.circle(frame, (dot_x, dot_y), 4, voice_color, cv2.FILLED)

    # Text.
    cv2.putText(
        frame, voice_text, (dot_x + 12, text_y),
        _FONT, _STATUS_FONT_SCALE, _STATUS_BAR_TEXT_COLOR, 1, cv2.LINE_AA,
    )

    # FPS counter (right-aligned).
    fps_text = f"{fps:.0f} FPS"
    (fps_w, _), _ = cv2.getTextSize(fps_text, _FONT, _STATUS_FONT_SCALE, 1)
    cv2.putText(
        frame, fps_text, (frame_w - fps_w - 12, text_y),
        _FONT, _STATUS_FONT_SCALE, _STATUS_BAR_TEXT_COLOR, 1, cv2.LINE_AA,
    )
