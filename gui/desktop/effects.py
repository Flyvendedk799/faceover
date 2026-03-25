"""HUD animation effects for the Jarvis-style heads-up display.

Every effect uses only OpenCV drawing primitives (cv2.line, cv2.circle,
cv2.rectangle, cv2.putText, cv2.addWeighted) for maximum performance at
30 fps.  All colours are BGR tuples matching the palette in config.py.

Each effect exposes:
    update(dt)  -- advance animation state by *dt* seconds
    draw(frame) -- render onto an HxWx3 uint8 BGR numpy array
"""

from __future__ import annotations

import math
from collections import deque
from enum import Enum, auto
from typing import Optional, Sequence

import cv2
import numpy as np

from config import (
    HUD_ACCENT,
    HUD_BG,
    HUD_PRIMARY,
    HUD_SECONDARY,
    HUD_TEXT,
    HUD_WARNING,
)
from core.types import BBox, ObjectDetection

# ── Shared constants ────────────────────────────────────────────────

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SMALL = cv2.FONT_HERSHEY_PLAIN
_TWO_PI = 2.0 * math.pi


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _alpha_rect(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    """Draw a filled semi-transparent rectangle on *frame* in-place."""
    fh, fw = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)
    if x2 <= x1 or y2 <= y1:
        return
    sub = frame[y1:y2, x1:x2]
    overlay = sub.copy()
    cv2.rectangle(overlay, (0, 0), (x2 - x1, y2 - y1), color, cv2.FILLED)
    cv2.addWeighted(overlay, alpha, sub, 1.0 - alpha, 0, sub)


def _dim_color(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    """Return *color* multiplied by *factor* (clamped 0-255)."""
    return (
        int(_clamp(color[0] * factor, 0, 255)),
        int(_clamp(color[1] * factor, 0, 255)),
        int(_clamp(color[2] * factor, 0, 255)),
    )


# =====================================================================
# ScanLine
# =====================================================================


class ScanLine:
    """Horizontal cyan line sweeping top-to-bottom across the frame.

    The line is drawn twice to simulate a glow: once wide and faded,
    then once thin and bright.  Wraps seamlessly on reaching the bottom.
    """

    def __init__(self, width: int, height: int, period: float = 3.0) -> None:
        self._width = width
        self._height = height
        self._period = period
        self._phase: float = 0.0  # 0..1

    # ---- API ----------------------------------------------------------

    def update(self, dt: float) -> None:
        """Advance the scan position by *dt* seconds."""
        self._phase = (self._phase + dt / self._period) % 1.0

    def draw(self, frame: np.ndarray) -> None:
        """Render the scan line onto *frame*."""
        y = int(self._phase * self._height)

        # Glow pass (wide, faded)
        glow_color = _dim_color(HUD_PRIMARY, 0.25)
        cv2.line(frame, (0, y), (self._width, y), glow_color, 5, cv2.LINE_AA)

        # Bright core
        cv2.line(frame, (0, y), (self._width, y), HUD_PRIMARY, 1, cv2.LINE_AA)

        # Faint trailing gradient (3 lines above with decreasing alpha)
        for i in range(1, 4):
            ty = y - i * 2
            if ty < 0:
                ty += self._height
            fade = _dim_color(HUD_PRIMARY, 0.12 / i)
            cv2.line(frame, (0, ty), (self._width, ty), fade, 1, cv2.LINE_AA)


# =====================================================================
# PulseRing
# =====================================================================


def _lerp_color(
    c1: tuple[int, int, int], c2: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    """Linearly interpolate between two BGR colours."""
    t = _clamp(t, 0.0, 1.0)
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


class PulseRing:
    """Expanding / contracting ring around a centre point.

    Smoothly pulses between *min_radius* and *max_radius* using a sine
    wave.  Colour defaults to cyan for known faces or amber for unknown.
    Setting *color* triggers a smooth 0.3s lerp transition.
    """

    _COLOR_LERP_DURATION = 0.3

    def __init__(
        self,
        cx: int,
        cy: int,
        min_radius: int = 30,
        max_radius: int = 55,
        color: tuple[int, int, int] = HUD_PRIMARY,
        period: float = 1.5,
    ) -> None:
        self.center: tuple[int, int] = (cx, cy)
        self._min_r = min_radius
        self._max_r = max_radius
        self._current_color: tuple[int, int, int] = color
        self._target_color: tuple[int, int, int] = color
        self._color_lerp: float = 1.0  # 1.0 = done
        self._period = period
        self._phase: float = 0.0

    @property
    def color(self) -> tuple[int, int, int]:
        return self._current_color

    @color.setter
    def color(self, value: tuple[int, int, int]) -> None:
        if value != self._target_color:
            self._target_color = value
            self._color_lerp = 0.0

    @property
    def display_color(self) -> tuple[int, int, int]:
        if self._color_lerp >= 1.0:
            return self._target_color
        return _lerp_color(self._current_color, self._target_color, self._color_lerp)

    # ---- API ----------------------------------------------------------

    def update(self, dt: float) -> None:
        self._phase = (self._phase + dt / self._period) % 1.0
        if self._color_lerp < 1.0:
            self._color_lerp += dt / self._COLOR_LERP_DURATION
            if self._color_lerp >= 1.0:
                self._color_lerp = 1.0
                self._current_color = self._target_color

    def draw(self, frame: np.ndarray) -> None:
        t = 0.5 * (1.0 + math.sin(_TWO_PI * self._phase))
        radius = int(self._min_r + t * (self._max_r - self._min_r))
        dc = self.display_color

        # Glow pass
        glow = _dim_color(dc, 0.3)
        cv2.circle(frame, self.center, radius + 2, glow, 2, cv2.LINE_AA)

        # Core ring
        cv2.circle(frame, self.center, radius, dc, 1, cv2.LINE_AA)


# =====================================================================
# TargetReticle
# =====================================================================


class TargetReticle:
    """Crosshair with corner brackets and a rotating arc indicator.

    Drawn around a bounding box for identified faces.
    Setting *color* triggers a smooth 0.3s lerp transition.
    """

    _COLOR_LERP_DURATION = 0.3

    def __init__(
        self,
        bbox: BBox,
        color: tuple[int, int, int] = HUD_PRIMARY,
        rotation_period: float = 4.0,
    ) -> None:
        self.bbox = bbox
        self._current_color: tuple[int, int, int] = color
        self._target_color: tuple[int, int, int] = color
        self._color_lerp: float = 1.0
        self._rot_period = rotation_period
        self._angle: float = 0.0

    @property
    def color(self) -> tuple[int, int, int]:
        return self._current_color

    @color.setter
    def color(self, value: tuple[int, int, int]) -> None:
        if value != self._target_color:
            self._target_color = value
            self._color_lerp = 0.0

    @property
    def display_color(self) -> tuple[int, int, int]:
        if self._color_lerp >= 1.0:
            return self._target_color
        return _lerp_color(self._current_color, self._target_color, self._color_lerp)

    # ---- API ----------------------------------------------------------

    def update(self, dt: float) -> None:
        self._angle = (self._angle + 360.0 * dt / self._rot_period) % 360.0
        if self._color_lerp < 1.0:
            self._color_lerp += dt / self._COLOR_LERP_DURATION
            if self._color_lerp >= 1.0:
                self._color_lerp = 1.0
                self._current_color = self._target_color

    def draw(self, frame: np.ndarray) -> None:
        b = self.bbox
        cx, cy = b.center
        x1, y1, x2, y2 = b.x1, b.y1, b.x2, b.y2
        dc = self.display_color

        # Corner bracket length (proportional to face size)
        cl = max(8, min(b.width, b.height) // 4)
        t = 2  # thickness

        # Top-left
        cv2.line(frame, (x1, y1), (x1 + cl, y1), dc, t, cv2.LINE_AA)
        cv2.line(frame, (x1, y1), (x1, y1 + cl), dc, t, cv2.LINE_AA)
        # Top-right
        cv2.line(frame, (x2, y1), (x2 - cl, y1), dc, t, cv2.LINE_AA)
        cv2.line(frame, (x2, y1), (x2, y1 + cl), dc, t, cv2.LINE_AA)
        # Bottom-left
        cv2.line(frame, (x1, y2), (x1 + cl, y2), dc, t, cv2.LINE_AA)
        cv2.line(frame, (x1, y2), (x1, y2 - cl), dc, t, cv2.LINE_AA)
        # Bottom-right
        cv2.line(frame, (x2, y2), (x2 - cl, y2), dc, t, cv2.LINE_AA)
        cv2.line(frame, (x2, y2), (x2, y2 - cl), dc, t, cv2.LINE_AA)

        # Small crosshair at center
        ch = 6
        thin = 1
        cv2.line(frame, (cx - ch, cy), (cx + ch, cy), dc, thin, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - ch), (cx, cy + ch), dc, thin, cv2.LINE_AA)

        # Rotating arc indicator around center
        arc_r = max(b.width, b.height) // 2 + 8
        start_angle = int(self._angle)
        cv2.ellipse(
            frame,
            (cx, cy),
            (arc_r, arc_r),
            0,
            start_angle,
            start_angle + 60,
            dc,
            1,
            cv2.LINE_AA,
        )
        # Second arc opposite side
        cv2.ellipse(
            frame,
            (cx, cy),
            (arc_r, arc_r),
            0,
            start_angle + 180,
            start_angle + 240,
            dc,
            1,
            cv2.LINE_AA,
        )


# =====================================================================
# WaveformBar
# =====================================================================


class WaveformBar:
    """Audio-level bar drawn as a series of thin vertical lines.

    Push new RMS values with :meth:`push`; the bar keeps the last 30
    samples for a rolling waveform look.
    """

    _HISTORY_LEN = 40

    def __init__(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        label: str = "",
        color_low: tuple[int, int, int] = HUD_ACCENT,
        color_high: tuple[int, int, int] = HUD_PRIMARY,
    ) -> None:
        self._x = x
        self._y = y
        self._w = w
        self._h = h
        self._label = label
        self._color_low = color_low
        self._color_high = color_high
        self._history: deque[float] = deque(
            [0.0] * self._HISTORY_LEN, maxlen=self._HISTORY_LEN
        )

    # ---- API ----------------------------------------------------------

    def push(self, rms: float) -> None:
        """Record an RMS sample (0.0 -- 1.0)."""
        self._history.append(_clamp(rms, 0.0, 1.0))

    def update(self, dt: float) -> None:
        """No time-based animation; kept for interface consistency."""
        pass

    def draw(self, frame: np.ndarray) -> None:
        # Semi-transparent background
        _alpha_rect(frame, self._x - 2, self._y - 2,
                     self._x + self._w + 2, self._y + self._h + 2,
                     HUD_BG, 0.5)

        n = len(self._history)
        if n == 0:
            return

        bar_spacing = max(1, self._w // n)
        for i, val in enumerate(self._history):
            bx = self._x + i * bar_spacing
            bar_h = int(val * self._h)
            if bar_h < 3:
                bar_h = 3

            # Lerp colour between low and high based on level
            t = val
            color = (
                int(self._color_low[0] * (1 - t) + self._color_high[0] * t),
                int(self._color_low[1] * (1 - t) + self._color_high[1] * t),
                int(self._color_low[2] * (1 - t) + self._color_high[2] * t),
            )
            cv2.line(
                frame,
                (bx, self._y + self._h),
                (bx, self._y + self._h - bar_h),
                color,
                max(1, bar_spacing - 1),
                cv2.LINE_AA,
            )

        # Label
        if self._label:
            cv2.putText(
                frame,
                self._label,
                (self._x, self._y - 5),
                _FONT,
                0.35,
                HUD_TEXT,
                1,
                cv2.LINE_AA,
            )


# =====================================================================
# ThinkingIndicator
# =====================================================================


class ThinkingIndicator:
    """Three pulsing dots displayed when the AI is processing.

    Each dot is offset in phase so they ripple sequentially.
    """

    def __init__(self, width: int, height: int, period: float = 1.2) -> None:
        self._width = width
        self._height = height
        self._period = period
        self._phase: float = 0.0
        self.active: bool = False

    # ---- API ----------------------------------------------------------

    def update(self, dt: float) -> None:
        if self.active:
            self._phase = (self._phase + dt / self._period) % 1.0

    def draw(self, frame: np.ndarray) -> None:
        if not self.active:
            return

        base_x = self._width // 2 - 20
        base_y = self._height - 50
        spacing = 20

        for i in range(3):
            offset = i / 3.0
            t = (self._phase + offset) % 1.0
            alpha = 0.5 * (1.0 + math.sin(_TWO_PI * t))
            radius = int(3 + 3 * alpha)
            color = _dim_color(HUD_PRIMARY, 0.3 + 0.7 * alpha)
            x = base_x + i * spacing
            cv2.circle(frame, (x, base_y), radius, color, cv2.FILLED, cv2.LINE_AA)

        # "PROCESSING" label
        label_color = _dim_color(HUD_PRIMARY, 0.6)
        cv2.putText(
            frame,
            "PROCESSING",
            (base_x - 25, base_y - 15),
            _FONT,
            0.4,
            label_color,
            1,
            cv2.LINE_AA,
        )


# =====================================================================
# ConnectionDot
# =====================================================================


class ConnectionDot:
    """Small status dot in the top-left showing connection state.

    Green = connected, amber = reconnecting, red = disconnected.
    Pulses gently when connected to show the system is alive.
    """

    def __init__(self, x: int = 14, y: int = 14) -> None:
        self._x = x
        self._y = y
        self._state = "disconnected"  # connected | reconnecting | disconnected
        self._phase: float = 0.0

    def set_state(self, state: str) -> None:
        self._state = state

    def update(self, dt: float) -> None:
        self._phase = (self._phase + dt / 2.0) % 1.0

    def draw(self, frame: np.ndarray) -> None:
        pulse = 0.7 + 0.3 * math.sin(_TWO_PI * self._phase)

        if self._state == "connected":
            color = _dim_color(HUD_ACCENT, pulse)
            label = "ONLINE"
        elif self._state == "reconnecting":
            color = _dim_color(HUD_WARNING, pulse)
            label = "RECONNECTING"
        else:
            color = _dim_color((0, 0, 200), 0.8)
            label = "OFFLINE"

        # Glow
        cv2.circle(frame, (self._x, self._y), 6, _dim_color(color, 0.3), -1, cv2.LINE_AA)
        # Core dot
        cv2.circle(frame, (self._x, self._y), 4, color, -1, cv2.LINE_AA)
        # Label
        cv2.putText(frame, label, (self._x + 12, self._y + 4),
                    _FONT, 0.3, _dim_color(color, 0.7), 1, cv2.LINE_AA)


# =====================================================================
# FaceInfoCard
# =====================================================================


class FaceInfoCard:
    """Brief info card shown near a face when first identified.

    Displays name, times seen, and fades after a few seconds.
    """

    _LIFETIME = 4.0
    _FADE_IN = 0.3
    _FADE_OUT = 1.0

    def __init__(
        self,
        name: str,
        times_seen: int,
        bbox: BBox,
        frame_w: int = 640,
        frame_h: int = 480,
    ) -> None:
        self.name = name
        self.times_seen = times_seen
        self._age: float = 0.0
        self._dead = False
        # Position: to the right of the face, or left if near right edge.
        if bbox.x2 + 130 < frame_w:
            self._x = bbox.x2 + 8
        else:
            self._x = max(4, bbox.x1 - 130)
        self._y = max(10, bbox.y1)
        self._frame_w = frame_w

    @property
    def is_dead(self) -> bool:
        return self._dead

    def update(self, dt: float) -> None:
        self._age += dt
        if self._age >= self._LIFETIME:
            self._dead = True

    def draw(self, frame: np.ndarray) -> None:
        if self._dead:
            return

        if self._age < self._FADE_IN:
            opacity = self._age / self._FADE_IN
        elif self._age > self._LIFETIME - self._FADE_OUT:
            opacity = (self._LIFETIME - self._age) / self._FADE_OUT
        else:
            opacity = 1.0

        x, y = self._x, self._y
        w, h = 120, 38

        # Clip to frame bounds.
        x = max(2, min(x, self._frame_w - w - 2))

        _alpha_rect(frame, x, y, x + w, y + h, HUD_BG, 0.65 * opacity)
        cv2.line(frame, (x, y), (x, y + h), _dim_color(HUD_PRIMARY, opacity), 2, cv2.LINE_AA)

        name_color = _dim_color(HUD_PRIMARY, opacity)
        cv2.putText(frame, self.name, (x + 6, y + 14),
                    _FONT, 0.4, name_color, 1, cv2.LINE_AA)

        sub = f"Seen {self.times_seen}x" if self.times_seen > 0 else "First time"
        sub_color = _dim_color(HUD_TEXT, 0.7 * opacity)
        cv2.putText(frame, sub, (x + 6, y + 30),
                    _FONT, 0.3, sub_color, 1, cv2.LINE_AA)


# =====================================================================
# DataPanel
# =====================================================================


class DataPanel:
    """Semi-transparent info panel with a cyan border and text content.

    Set text via :attr:`lines` then call :meth:`draw`.
    """

    def __init__(
        self,
        x: int,
        y: int,
        width: int = 200,
        line_height: int = 18,
        bg_alpha: float = 0.6,
    ) -> None:
        self.x = x
        self.y = y
        self.width = width
        self._line_h = line_height
        self._bg_alpha = bg_alpha
        self.lines: list[str] = []

    # ---- API ----------------------------------------------------------

    def update(self, dt: float) -> None:
        pass

    def draw(self, frame: np.ndarray) -> None:
        if not self.lines:
            return

        pad = 8
        h = pad * 2 + self._line_h * len(self.lines)

        # Background
        _alpha_rect(frame, self.x, self.y, self.x + self.width, self.y + h,
                     HUD_BG, self._bg_alpha)

        # Border
        cv2.rectangle(
            frame,
            (self.x, self.y),
            (self.x + self.width, self.y + h),
            HUD_PRIMARY,
            1,
            cv2.LINE_AA,
        )

        # Text
        for i, line in enumerate(self.lines):
            ty = self.y + pad + self._line_h * (i + 1) - 4
            cv2.putText(
                frame, line, (self.x + pad, ty),
                _FONT, 0.4, HUD_TEXT, 1, cv2.LINE_AA,
            )


# =====================================================================
# ObjectLabel
# =====================================================================


class ObjectLabel:
    """Label for a detected object with corner brackets and a name tag.

    Instantiated per-frame from :class:`ObjectDetection` data.
    Uses Jarvis-style corner brackets for visual consistency with faces.
    """

    def __init__(self, obj: ObjectDetection) -> None:
        display_label = obj.display_label or obj.label
        if obj.identity_status == "confirmed":
            prefix = "LOCK"
        elif obj.is_focus:
            prefix = "FOCUS"
        elif obj.identity_status == "candidate":
            prefix = "MAYBE"
        else:
            prefix = ""
        label_bits = [bit for bit in (prefix, display_label, f"{int(obj.confidence * 100)}%") if bit]
        self._label = " ".join(label_bits)
        self._bbox = obj.bbox
        self._cx, self._cy = obj.bbox.center
        self._is_focus = obj.is_focus
        self._identity_status = obj.identity_status
        # Brighter at higher confidence, with extra emphasis for focus.
        self._alpha = max(0.4, min(1.0, obj.confidence + (0.18 if obj.is_focus else 0.0)))

    # ---- API ----------------------------------------------------------

    def update(self, dt: float) -> None:
        pass

    def draw(self, frame: np.ndarray) -> None:
        b = self._bbox
        x1, y1, x2, y2 = b.x1, b.y1, b.x2, b.y2
        if self._is_focus:
            color = _dim_color(HUD_PRIMARY, self._alpha)
        elif self._identity_status == "confirmed":
            color = _dim_color((136, 255, 0), self._alpha)
        else:
            color = _dim_color(HUD_ACCENT, self._alpha)

        # Corner brackets (like face reticles but thinner).
        cl = max(6, min(b.width, b.height) // 5)
        t = 2 if self._is_focus else 1
        cv2.line(frame, (x1, y1), (x1 + cl, y1), color, t, cv2.LINE_AA)
        cv2.line(frame, (x1, y1), (x1, y1 + cl), color, t, cv2.LINE_AA)
        cv2.line(frame, (x2, y1), (x2 - cl, y1), color, t, cv2.LINE_AA)
        cv2.line(frame, (x2, y1), (x2, y1 + cl), color, t, cv2.LINE_AA)
        cv2.line(frame, (x1, y2), (x1 + cl, y2), color, t, cv2.LINE_AA)
        cv2.line(frame, (x1, y2), (x1, y2 - cl), color, t, cv2.LINE_AA)
        cv2.line(frame, (x2, y2), (x2 - cl, y2), color, t, cv2.LINE_AA)
        cv2.line(frame, (x2, y2), (x2, y2 - cl), color, t, cv2.LINE_AA)

        # Label above the bounding box.
        (tw, th), _ = cv2.getTextSize(self._label, _FONT, 0.42, 1)
        lx = x1
        ly = max(th + 4, y1 - 6)
        _alpha_rect(frame, lx - 3, ly - th - 3, lx + tw + 5, ly + 4,
                     HUD_BG, 0.55)
        cv2.putText(
            frame, self._label, (lx, ly),
            _FONT, 0.42, color, 1, cv2.LINE_AA,
        )


# =====================================================================
# BootSequence
# =====================================================================


class _BootPhase(Enum):
    SCANNING = auto()
    TEXT_TYPING = auto()
    STATUS_LINES = auto()
    DONE = auto()


class BootSequence:
    """Startup animation lasting ~3 seconds.

    Phases:
        1. SCANNING  (0--1 s) -- dark screen with a sweep line.
        2. TEXT_TYPING (1--2 s) -- title types in character by character.
        3. STATUS_LINES (2--3 s) -- subsystems check in one by one.
        4. DONE -- ``is_complete`` becomes ``True``.
    """

    _TITLE = "FACEVOICE SYSTEM v2.0"
    _STATUS_ITEMS = [
        ("Camera", "OK"),
        ("Vision", "OK"),
        ("Memory", "OK"),
        ("Voice", "OK"),
    ]

    def __init__(self, width: int, height: int) -> None:
        self._w = width
        self._h = height
        self._elapsed: float = 0.0
        self._phase = _BootPhase.SCANNING
        self._scan = ScanLine(width, height, period=1.0)

    # ---- API ----------------------------------------------------------

    @property
    def is_complete(self) -> bool:
        return self._phase == _BootPhase.DONE

    def update(self, dt: float) -> None:
        self._elapsed += dt
        self._scan.update(dt)

        if self._elapsed < 1.0:
            self._phase = _BootPhase.SCANNING
        elif self._elapsed < 2.0:
            self._phase = _BootPhase.TEXT_TYPING
        elif self._elapsed < 3.0:
            self._phase = _BootPhase.STATUS_LINES
        else:
            self._phase = _BootPhase.DONE

    def draw(self, frame: np.ndarray) -> None:
        # Darken entire frame
        _alpha_rect(frame, 0, 0, self._w, self._h, (0, 0, 0), 0.85)

        if self._phase == _BootPhase.SCANNING:
            self._scan.draw(frame)
            # Faint "INITIALIZING..." text
            cv2.putText(
                frame, "INITIALIZING...",
                (self._w // 2 - 80, self._h // 2),
                _FONT, 0.5, _dim_color(HUD_PRIMARY, 0.5), 1, cv2.LINE_AA,
            )

        elif self._phase == _BootPhase.TEXT_TYPING:
            self._scan.draw(frame)
            # How many characters to show
            t = self._elapsed - 1.0  # 0..1
            n_chars = int(t * len(self._TITLE) / 0.8)  # finish at 0.8s
            n_chars = min(n_chars, len(self._TITLE))
            text = self._TITLE[:n_chars]

            (tw, th), _ = cv2.getTextSize(text, _FONT, 0.7, 2)
            tx = self._w // 2 - 130
            ty = self._h // 2 - 20

            # Glow
            cv2.putText(frame, text, (tx, ty), _FONT, 0.7,
                        _dim_color(HUD_PRIMARY, 0.3), 3, cv2.LINE_AA)
            # Bright
            cv2.putText(frame, text, (tx, ty), _FONT, 0.7,
                        HUD_PRIMARY, 1, cv2.LINE_AA)

            # Blinking cursor
            if int(self._elapsed * 6) % 2 == 0:
                cursor_x = tx + tw + 4
                cv2.line(frame, (cursor_x, ty - th), (cursor_x, ty + 2),
                         HUD_PRIMARY, 1, cv2.LINE_AA)

        elif self._phase == _BootPhase.STATUS_LINES:
            self._scan.draw(frame)

            # Title (fully typed)
            tx = self._w // 2 - 130
            ty = self._h // 2 - 20
            cv2.putText(frame, self._TITLE, (tx, ty), _FONT, 0.7,
                        HUD_PRIMARY, 1, cv2.LINE_AA)

            # Horizontal rule
            cv2.line(frame, (tx, ty + 10), (tx + 280, ty + 10),
                     _dim_color(HUD_PRIMARY, 0.4), 1, cv2.LINE_AA)

            # Status lines appear one by one
            t = self._elapsed - 2.0  # 0..1
            n_lines = int(t / 0.22) + 1
            n_lines = min(n_lines, len(self._STATUS_ITEMS))

            for i in range(n_lines):
                name, status = self._STATUS_ITEMS[i]
                line_text = f"  {name}..."
                line_y = ty + 35 + i * 22

                cv2.putText(frame, line_text, (tx, line_y),
                            _FONT, 0.45, HUD_TEXT, 1, cv2.LINE_AA)

                # Status appears slightly after the line itself
                progress = t - i * 0.22
                if progress > 0.12:
                    cv2.putText(frame, status, (tx + 140, line_y),
                                _FONT, 0.45, HUD_ACCENT, 1, cv2.LINE_AA)


# =====================================================================
# HighlightBox
# =====================================================================


class HighlightBox:
    """AI-controlled highlight overlay that appears on the HUD.

    Draws a labeled bounding box at a named screen region with a brief
    fade-in and fade-out animation.
    """

    _LIFETIME = 5.0
    _FADE_IN = 0.3
    _FADE_OUT = 1.0

    # Named regions → (x1_frac, y1_frac, x2_frac, y2_frac) of frame
    _REGIONS = {
        "center":       (0.30, 0.25, 0.70, 0.75),
        "left":         (0.02, 0.20, 0.40, 0.80),
        "right":        (0.60, 0.20, 0.98, 0.80),
        "top":          (0.20, 0.02, 0.80, 0.40),
        "bottom":       (0.20, 0.60, 0.80, 0.98),
        "top-left":     (0.02, 0.02, 0.40, 0.40),
        "top-right":    (0.60, 0.02, 0.98, 0.40),
        "bottom-left":  (0.02, 0.60, 0.40, 0.98),
        "bottom-right": (0.60, 0.60, 0.98, 0.98),
        "hand":         (0.25, 0.45, 0.75, 0.90),
    }

    def __init__(
        self,
        label: str,
        region: str = "center",
        color: tuple[int, int, int] = HUD_PRIMARY,
        frame_w: int = 640,
        frame_h: int = 480,
        bbox: Optional[BBox] = None,
    ) -> None:
        self.label = label
        self.color = color
        self._age: float = 0.0
        self._dead = False

        if bbox is not None:
            self._x1 = bbox.x1
            self._y1 = bbox.y1
            self._x2 = bbox.x2
            self._y2 = bbox.y2
        else:
            fracs = self._REGIONS.get(region, self._REGIONS["center"])
            self._x1 = int(fracs[0] * frame_w)
            self._y1 = int(fracs[1] * frame_h)
            self._x2 = int(fracs[2] * frame_w)
            self._y2 = int(fracs[3] * frame_h)

    @property
    def is_dead(self) -> bool:
        return self._dead

    def update(self, dt: float) -> None:
        self._age += dt
        if self._age >= self._LIFETIME:
            self._dead = True

    def draw(self, frame: np.ndarray) -> None:
        if self._dead:
            return

        # Opacity curve
        if self._age < self._FADE_IN:
            opacity = self._age / self._FADE_IN
        elif self._age > self._LIFETIME - self._FADE_OUT:
            opacity = (self._LIFETIME - self._age) / self._FADE_OUT
        else:
            opacity = 1.0

        dc = _dim_color(self.color, opacity)
        glow = _dim_color(self.color, 0.2 * opacity)

        # Glow box
        cv2.rectangle(frame, (self._x1 - 1, self._y1 - 1),
                       (self._x2 + 1, self._y2 + 1), glow, 3, cv2.LINE_AA)
        # Main box
        cv2.rectangle(frame, (self._x1, self._y1),
                       (self._x2, self._y2), dc, 2, cv2.LINE_AA)

        # Corner brackets (like TargetReticle)
        cl = 15
        t = 2
        x1, y1, x2, y2 = self._x1, self._y1, self._x2, self._y2
        cv2.line(frame, (x1, y1), (x1 + cl, y1), dc, t, cv2.LINE_AA)
        cv2.line(frame, (x1, y1), (x1, y1 + cl), dc, t, cv2.LINE_AA)
        cv2.line(frame, (x2, y1), (x2 - cl, y1), dc, t, cv2.LINE_AA)
        cv2.line(frame, (x2, y1), (x2, y1 + cl), dc, t, cv2.LINE_AA)
        cv2.line(frame, (x1, y2), (x1 + cl, y2), dc, t, cv2.LINE_AA)
        cv2.line(frame, (x1, y2), (x1, y2 - cl), dc, t, cv2.LINE_AA)
        cv2.line(frame, (x2, y2), (x2 - cl, y2), dc, t, cv2.LINE_AA)
        cv2.line(frame, (x2, y2), (x2, y2 - cl), dc, t, cv2.LINE_AA)

        # Label above box
        (tw, th), _ = cv2.getTextSize(self.label, _FONT, 0.5, 1)
        lx = (self._x1 + self._x2) // 2 - tw // 2
        ly = max(th + 8, self._y1 - 10)
        _alpha_rect(frame, lx - 6, ly - th - 4, lx + tw + 6, ly + 6,
                     HUD_BG, 0.6 * opacity)
        # Glow text
        cv2.putText(frame, self.label, (lx, ly), _FONT, 0.5,
                    _dim_color(self.color, 0.3 * opacity), 3, cv2.LINE_AA)
        # Bright text
        cv2.putText(frame, self.label, (lx, ly), _FONT, 0.5,
                    dc, 1, cv2.LINE_AA)


# =====================================================================
# CornerWidget
# =====================================================================


class StatusToast:
    """Animated toast notification that slides in from the left and fades out.

    Used for tool calls, tool results, memory saves, and system events.
    """

    _LIFETIME = 3.0  # seconds total
    _SLIDE_IN = 0.2  # seconds to slide in
    _FADE_OUT = 0.8  # seconds to fade out at end

    def __init__(
        self,
        text: str,
        icon: str = "",
        color: tuple[int, int, int] = HUD_PRIMARY,
        y_slot: int = 0,
        width: int = 640,
    ) -> None:
        self.text = text
        self.icon = icon
        self.color = color
        self._y_base = 60 + y_slot * 28
        self._width = width
        self._age: float = 0.0
        self._dead = False

    @property
    def is_dead(self) -> bool:
        return self._dead

    def update(self, dt: float) -> None:
        self._age += dt
        if self._age >= self._LIFETIME:
            self._dead = True

    def draw(self, frame: np.ndarray) -> None:
        if self._dead:
            return

        # Compute slide-in (0..1) and opacity
        if self._age < self._SLIDE_IN:
            slide = self._age / self._SLIDE_IN
        else:
            slide = 1.0

        remaining = self._LIFETIME - self._age
        if remaining < self._FADE_OUT:
            opacity = remaining / self._FADE_OUT
        else:
            opacity = 1.0

        # Position: slide from left
        max_x = 12
        x = int(-200 + (200 + max_x) * slide)
        y = self._y_base

        label = f"{self.icon} {self.text}" if self.icon else self.text
        (tw, th), _ = cv2.getTextSize(label, _FONT, 0.38, 1)

        # Background pill
        color_dim = _dim_color(self.color, 0.3 * opacity)
        _alpha_rect(frame, x - 4, y - th - 4, x + tw + 8, y + 6,
                     HUD_BG, 0.6 * opacity)

        # Left accent bar
        bar_color = _dim_color(self.color, opacity)
        cv2.line(frame, (max(0, x - 4), y - th - 4),
                 (max(0, x - 4), y + 6), bar_color, 2, cv2.LINE_AA)

        # Text
        text_color = _dim_color(self.color, 0.9 * opacity)
        cv2.putText(frame, label, (x, y), _FONT, 0.38,
                    text_color, 1, cv2.LINE_AA)


class CornerWidget:
    """Compact stats display for a frame corner.

    Call :meth:`set_values` each frame, then :meth:`draw`.
    Each stat line is color-coded based on its value.
    """

    def __init__(self, x: int, y: int, width: int = 170) -> None:
        self._x = x
        self._y = y
        self._w = width
        self._lines: list[tuple[str, tuple[int, int, int]]] = []

    # ---- API ----------------------------------------------------------

    def set_values(
        self,
        fps: float = 0.0,
        faces: int = 0,
        objects: int = 0,
        memories: int = 0,
        latency_ms: float = 0.0,
    ) -> None:
        """Update the displayed values for the next draw call."""
        # Color-code FPS: green >= 50, amber 25-49, red < 25
        if fps >= 50:
            fps_color = HUD_ACCENT
        elif fps >= 25:
            fps_color = HUD_WARNING
        else:
            fps_color = (0, 100, 255)  # red BGR

        # Color-code latency: green < 1500, amber 1500-3000, red > 3000
        # (Realtime API round-trip is typically 1-3s, this is normal)
        if latency_ms <= 0:
            lat_color = _dim_color(HUD_TEXT, 0.5)
            lat_text = f"LAT    --"
        elif latency_ms < 1500:
            lat_color = HUD_ACCENT
            lat_text = f"LAT  {latency_ms/1000:.1f}s"
        elif latency_ms < 3000:
            lat_color = HUD_WARNING
            lat_text = f"LAT  {latency_ms/1000:.1f}s"
        else:
            lat_color = (0, 100, 255)
            lat_text = f"LAT  {latency_ms/1000:.1f}s"

        self._lines = [
            (f"FPS  {fps:5.1f}", fps_color),
            (f"FACE {faces:5d}", HUD_PRIMARY),
            (f"OBJ  {objects:5d}", HUD_TEXT),
            (f"MEM  {memories:5d}", HUD_SECONDARY),
            (lat_text, lat_color),
        ]

    def update(self, dt: float) -> None:
        pass

    def draw(self, frame: np.ndarray) -> None:
        if not self._lines:
            return

        line_h = 16
        pad = 6
        h = pad * 2 + line_h * len(self._lines)

        # Background
        _alpha_rect(frame, self._x, self._y,
                     self._x + self._w, self._y + h, HUD_BG, 0.5)

        # Border (top and left accent lines only -- minimalist)
        cv2.line(frame, (self._x, self._y),
                 (self._x + self._w, self._y), HUD_PRIMARY, 1, cv2.LINE_AA)
        cv2.line(frame, (self._x, self._y),
                 (self._x, self._y + h), HUD_PRIMARY, 1, cv2.LINE_AA)

        # Text — each line has its own color
        for i, (line, color) in enumerate(self._lines):
            ty = self._y + pad + line_h * (i + 1) - 3
            cv2.putText(frame, line, (self._x + pad, ty),
                        _FONT, 0.38, color, 1, cv2.LINE_AA)


# =====================================================================
# PerfOverlay
# =====================================================================


class PerfOverlay:
    """Toggleable performance timing display showing per-stage costs.

    Shows horizontal bars for each pipeline stage (detection, YOLO,
    motion, HUD) with millisecond labels.
    """

    def __init__(self, x: int = 10, y: int = 60, width: int = 200) -> None:
        self._x = x
        self._y = y
        self._w = width
        self.visible = False
        self._timings: dict[str, float] = {}

    def set_timing(self, stage: str, ms: float) -> None:
        """Record a timing measurement for a pipeline stage."""
        self._timings[stage] = ms

    def draw(self, frame: np.ndarray) -> None:
        if not self.visible or not self._timings:
            return

        bar_h = 12
        pad = 4
        n = len(self._timings)
        total_h = pad * 2 + (bar_h + 3) * n

        _alpha_rect(frame, self._x, self._y,
                     self._x + self._w + 60, self._y + total_h,
                     HUD_BG, 0.7)

        max_ms = max(self._timings.values(), default=1) or 1

        for i, (stage, ms) in enumerate(self._timings.items()):
            y = self._y + pad + i * (bar_h + 3)
            bar_w = int((ms / max(max_ms, 100)) * self._w)
            bar_w = max(2, min(bar_w, self._w))

            # Color: green < 20ms, yellow < 50ms, red >= 50ms
            if ms < 20:
                color = HUD_ACCENT
            elif ms < 50:
                color = HUD_WARNING
            else:
                color = (0, 100, 255)

            cv2.rectangle(frame, (self._x, y), (self._x + bar_w, y + bar_h),
                          color, cv2.FILLED)
            label = f"{stage}: {ms:.0f}ms"
            cv2.putText(frame, label, (self._x + self._w + 5, y + bar_h - 2),
                        _FONT, 0.3, HUD_TEXT, 1, cv2.LINE_AA)
