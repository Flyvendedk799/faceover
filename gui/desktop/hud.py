"""Iron Man Jarvis-style heads-up display renderer.

Orchestrates all HUD effects from :mod:`gui.desktop.effects` and draws
them onto each BGR video frame.  The typical call pattern from the main
loop is::

    hud = HudRenderer(width, height)
    hud.start_boot_sequence()

    while running:
        frame = camera.read()
        hud.update(faces, objects, ...)
        hud.draw(frame)
        cv2.imshow("FaceVoice", frame)

All colours are BGR.  Drawing uses only OpenCV primitives so no
additional GUI toolkit is needed.
"""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from config import (
    HUD_ACCENT,
    HUD_BG,
    HUD_PRIMARY,
    HUD_TEXT,
    HUD_WARNING,
)
from core.types import ObjectDetection, TrackedFace

from gui.desktop.effects import (
    BootSequence,
    ConnectionDot,
    CornerWidget,
    FaceInfoCard,
    HighlightBox,
    ObjectLabel,
    PerfOverlay,
    PulseRing,
    ScanLine,
    StatusToast,
    TargetReticle,
    ThinkingIndicator,
    WaveformBar,
    _alpha_rect,
    _dim_color,
)

# ── Drawing helpers ──────────────────────────────────────────────────

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _draw_face_name(
    frame: np.ndarray,
    face: TrackedFace,
) -> None:
    """Draw a name label beneath the face bounding box.

    Known faces show their name in cyan; unknown faces show
    "UNKNOWN" with elapsed visibility time in amber.
    All text is clipped to frame bounds.
    """
    fh, fw = frame.shape[:2]

    if face.is_known:
        label = face.person_name or "IDENTIFIED"
        color = HUD_PRIMARY
        sub_label = f"ID CONF {int(face.match_score * 100)}%"
    else:
        secs = face.seconds_visible
        label = "UNKNOWN"
        color = HUD_WARNING
        sub_label = f"TRACKING {secs:.1f}s"

    cx, _ = face.bbox.center
    by = min(face.bbox.y2 + 16, fh - 20)

    # --- Main label (clipped) ---
    (tw, th), _ = cv2.getTextSize(label, _FONT, 0.5, 1)
    lx = max(4, min(cx - tw // 2, fw - tw - 4))

    _alpha_rect(frame, lx - 6, by - th - 4, lx + tw + 6, by + 6,
                HUD_BG, 0.55)

    cv2.putText(frame, label, (lx, by), _FONT, 0.5,
                _dim_color(color, 0.3), 3, cv2.LINE_AA)
    cv2.putText(frame, label, (lx, by), _FONT, 0.5,
                color, 1, cv2.LINE_AA)

    # --- Sub-label (clipped) ---
    (sw, sh), _ = cv2.getTextSize(sub_label, _FONT, 0.32, 1)
    sx = max(4, min(cx - sw // 2, fw - sw - 4))
    sy = min(by + sh + 8, fh - 4)
    cv2.putText(frame, sub_label, (sx, sy), _FONT, 0.32,
                _dim_color(color, 0.6), 1, cv2.LINE_AA)


def _draw_edge_ticks(frame: np.ndarray, width: int, height: int) -> None:
    """Draw subtle tick marks along the frame edges for a HUD feel."""
    color = _dim_color(HUD_PRIMARY, 0.2)
    tick_len = 8

    # Top and bottom edges
    for x in range(0, width, 40):
        cv2.line(frame, (x, 0), (x, tick_len), color, 1)
        cv2.line(frame, (x, height), (x, height - tick_len), color, 1)

    # Left and right edges
    for y in range(0, height, 40):
        cv2.line(frame, (0, y), (tick_len, y), color, 1)
        cv2.line(frame, (width, y), (width - tick_len, y), color, 1)


def _draw_center_reticle(frame: np.ndarray, width: int, height: int) -> None:
    """Draw a faint centre-of-frame reticle."""
    cx, cy = width // 2, height // 2
    color = _dim_color(HUD_PRIMARY, 0.15)
    gap = 12
    arm = 25

    # Four arms with a gap in the middle
    cv2.line(frame, (cx - arm, cy), (cx - gap, cy), color, 1, cv2.LINE_AA)
    cv2.line(frame, (cx + gap, cy), (cx + arm, cy), color, 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - arm), (cx, cy - gap), color, 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy + gap), (cx, cy + arm), color, 1, cv2.LINE_AA)


# =====================================================================
# HudRenderer
# =====================================================================


class HudRenderer:
    """Iron Man Jarvis-style heads-up display renderer.

    Manages all active effects and orchestrates drawing onto each frame.
    Call :meth:`update` then :meth:`draw` on every frame.

    Args:
        width:  Frame width in pixels (default 640).
        height: Frame height in pixels (default 480).
    """

    def __init__(self, width: int = 640, height: int = 480) -> None:
        self._width = width
        self._height = height
        self._frame_count: int = 0
        self._last_time: float = time.monotonic()

        # ---- Persistent effects -----------------------------------------
        self._scan = ScanLine(width, height)
        self._thinking = ThinkingIndicator(width, height)
        self._waveform_mic = WaveformBar(
            x=10, y=height - 40, w=150, h=28, label="MIC",
        )
        self._waveform_ai = WaveformBar(
            x=width - 160, y=height - 40, w=150, h=28, label="AI",
        )
        self._corner_stats = CornerWidget(x=width - 180, y=10)

        # ---- Dynamic effects (per-face / per-object) --------------------
        self._face_rings: dict[str, PulseRing] = {}
        self._face_reticles: dict[str, TargetReticle] = {}
        self._object_labels: list[ObjectLabel] = []

        # ---- Toast notifications -----------------------------------------
        self._toasts: list[StatusToast] = []
        self._max_toasts = 4

        # ---- AI-controlled highlights ------------------------------------
        self._highlights: list[HighlightBox] = []

        # ---- Connection status dot ----------------------------------------
        self._conn_dot = ConnectionDot(x=14, y=14)

        # ---- Performance overlay (toggle with P key) ─────────────────────
        self._perf = PerfOverlay(x=10, y=60, width=160)

        # ---- Face info cards (shown briefly on identification) -----------
        self._face_cards: list[FaceInfoCard] = []

        # ---- State ------------------------------------------------------
        self._boot: Optional[BootSequence] = None
        self._faces: list[TrackedFace] = []
        self._is_speaking: bool = False
        self._is_thinking: bool = False

    # ── Public API ────────────────────────────────────────────────────

    def start_boot_sequence(self) -> None:
        """Trigger the 3-second startup animation."""
        self._boot = BootSequence(self._width, self._height)

    @property
    def boot_complete(self) -> bool:
        """``True`` once the boot animation has finished (or was never started)."""
        return self._boot is None or self._boot.is_complete

    def add_toast(
        self,
        text: str,
        icon: str = "",
        color: tuple[int, int, int] = HUD_PRIMARY,
    ) -> None:
        """Show a slide-in toast notification on the HUD."""
        # Remove dead toasts
        self._toasts = [t for t in self._toasts if not t.is_dead]
        # Limit active toasts
        if len(self._toasts) >= self._max_toasts:
            self._toasts.pop(0)
        slot = len(self._toasts)
        self._toasts.append(
            StatusToast(text, icon=icon, color=color, y_slot=slot,
                        width=self._width)
        )

    def toggle_perf_overlay(self) -> None:
        """Toggle the performance timing overlay on/off."""
        self._perf.visible = not self._perf.visible

    def set_perf_timing(self, stage: str, ms: float) -> None:
        """Record a per-stage timing for the performance overlay."""
        self._perf.set_timing(stage, ms)

    def set_connection_state(self, state: str) -> None:
        """Set connection status: 'connected', 'reconnecting', 'disconnected'."""
        self._conn_dot.set_state(state)

    def show_face_card(
        self, name: str, times_seen: int, bbox: "BBox",
    ) -> None:
        """Show a brief info card next to a newly identified face."""
        self._face_cards = [c for c in self._face_cards if not c.is_dead]
        if len(self._face_cards) >= 3:
            self._face_cards.pop(0)
        self._face_cards.append(
            FaceInfoCard(name, times_seen, bbox,
                         frame_w=self._width, frame_h=self._height)
        )

    def add_highlight(
        self,
        label: str,
        region: str = "center",
        color: tuple[int, int, int] = HUD_PRIMARY,
        bbox: BBox | None = None,
    ) -> None:
        """Add an AI-controlled highlight box on the HUD."""
        self._highlights = [h for h in self._highlights if not h.is_dead]
        if len(self._highlights) >= 3:
            self._highlights.pop(0)
        self._highlights.append(
            HighlightBox(label, region=region, color=color,
                         frame_w=self._width, frame_h=self._height, bbox=bbox)
        )

    def update(
        self,
        faces: list[TrackedFace],
        objects: list[ObjectDetection],
        voice_speaking: bool = False,
        voice_thinking: bool = False,
        mic_rms: float = 0.0,
        ai_rms: float = 0.0,
        fps: float = 0.0,
        memory_count: int = 0,
        latency_ms: float = 0.0,
    ) -> None:
        """Update all effect states.  Call once per frame *before* :meth:`draw`.

        Args:
            faces:          Currently tracked faces.
            objects:        Currently detected objects.
            voice_speaking: ``True`` while the AI voice is outputting audio.
            voice_thinking: ``True`` while awaiting an AI response.
            mic_rms:        Microphone input level (0.0 -- 1.0).
            ai_rms:         AI audio output level (0.0 -- 1.0).
            fps:            Current processing FPS.
            memory_count:   Number of memories stored.
            latency_ms:     Voice round-trip latency in milliseconds.
        """
        now = time.monotonic()
        dt = now - self._last_time
        self._last_time = now
        self._frame_count += 1

        # Store faces for draw()
        self._faces = faces
        self._is_speaking = voice_speaking
        self._is_thinking = voice_thinking

        # ---- Boot sequence (overrides everything) -----------------------
        if self._boot is not None and not self._boot.is_complete:
            self._boot.update(dt)
            return  # skip normal updates during boot

        # ---- Persistent effects -----------------------------------------
        self._scan.update(dt)

        self._thinking.active = voice_thinking
        self._thinking.update(dt)

        # Smooth audio levels with exponential moving average.
        self._smoothed_mic = 0.6 * getattr(self, '_smoothed_mic', 0.0) + 0.4 * mic_rms
        self._smoothed_ai = 0.6 * getattr(self, '_smoothed_ai', 0.0) + 0.4 * ai_rms
        self._waveform_mic.push(self._smoothed_mic)
        self._waveform_ai.push(self._smoothed_ai)

        self._corner_stats.set_values(
            fps=fps,
            faces=len(faces),
            objects=len(objects),
            memories=memory_count,
            latency_ms=latency_ms,
        )

        # ---- Face effects (sync with live face list) --------------------
        current_ids = {f.track_id for f in faces}

        # Remove effects for faces no longer visible
        for tid in list(self._face_rings):
            if tid not in current_ids:
                del self._face_rings[tid]
                self._face_reticles.pop(tid, None)

        # Add / update effects for each face
        for face in faces:
            cx, cy = face.bbox.center
            tid = face.track_id

            if tid not in self._face_rings:
                ring_color = HUD_PRIMARY if face.is_known else HUD_WARNING
                # Scale ring radius to face size
                half = max(face.bbox.width, face.bbox.height) // 2
                self._face_rings[tid] = PulseRing(
                    cx, cy,
                    min_radius=half + 5,
                    max_radius=half + 20,
                    color=ring_color,
                )
                if face.is_known:
                    self._face_reticles[tid] = TargetReticle(
                        face.bbox, color=HUD_PRIMARY,
                    )
                else:
                    # Unknown faces get an amber reticle too
                    self._face_reticles[tid] = TargetReticle(
                        face.bbox, color=HUD_WARNING,
                    )
            else:
                # Update position
                self._face_rings[tid].center = (cx, cy)
                # Update ring colour if recognition status changed
                ring_color = HUD_PRIMARY if face.is_known else HUD_WARNING
                self._face_rings[tid].color = ring_color
                # Pulse faster when engagement is high.
                engagement = getattr(face, 'engagement', 0.0)
                self._face_rings[tid]._period = 1.5 - 0.8 * engagement
                if tid in self._face_reticles:
                    self._face_reticles[tid].bbox = face.bbox
                    self._face_reticles[tid].color = ring_color

            self._face_rings[tid].update(dt)
            if tid in self._face_reticles:
                self._face_reticles[tid].update(dt)

        # ---- Object labels (recreated each frame) -----------------------
        self._object_labels = [ObjectLabel(obj) for obj in objects[:10]]

        # ---- Toasts (update and prune dead) ─────────────────────────────
        for toast in self._toasts:
            toast.update(dt)
        self._toasts = [t for t in self._toasts if not t.is_dead]

        # ---- Connection dot ─────────────────────────────────────────────
        self._conn_dot.update(dt)

        # ---- Face info cards ────────────────────────────────────────────
        for card in self._face_cards:
            card.update(dt)
        self._face_cards = [c for c in self._face_cards if not c.is_dead]

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Draw all HUD elements onto *frame*.  Returns the same array.

        Args:
            frame: HxWx3 uint8 BGR image (modified in-place).

        Returns:
            The same *frame* array with the HUD composited on top.
        """
        # ---- Boot sequence takes over the whole frame -------------------
        if self._boot is not None and not self._boot.is_complete:
            self._boot.draw(frame)
            return frame

        # ---- Layer 0: Edge decoration -----------------------------------
        _draw_edge_ticks(frame, self._width, self._height)
        _draw_center_reticle(frame, self._width, self._height)

        # ---- Layer 1: Scan line (subtle background) ---------------------
        self._scan.draw(frame)

        # ---- Layer 2: Object labels -------------------------------------
        for label in self._object_labels:
            label.draw(frame)

        # ---- Layer 3: Face rings and reticles ---------------------------
        for ring in self._face_rings.values():
            ring.draw(frame)
        for reticle in self._face_reticles.values():
            reticle.draw(frame)

        # ---- Layer 4: Face name labels (on top of rings) ----------------
        for face in self._faces:
            _draw_face_name(frame, face)

        # ---- Layer 5: Corner stats --------------------------------------
        self._corner_stats.draw(frame)

        # ---- Layer 6: Audio waveforms -----------------------------------
        self._waveform_mic.draw(frame)
        self._waveform_ai.draw(frame)

        # ---- Layer 7: Thinking indicator --------------------------------
        if self._is_thinking:
            self._thinking.draw(frame)

        # ---- Layer 8: Connection status dot ─────────────────────────────
        self._conn_dot.draw(frame)

        # ---- Layer 10: Face info cards ──────────────────────────────────
        for card in self._face_cards:
            card.draw(frame)

        # ---- Layer 11: Toast notifications ──────────────────────────────
        for toast in self._toasts:
            toast.draw(frame)

        # ---- Layer 12: Performance overlay (toggle with P) ──────────────
        self._perf.draw(frame)

        return frame
