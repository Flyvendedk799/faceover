"""Main application window for the FaceVoice desktop GUI.

Displays the live camera feed with HUD overlays, a status bar, and a
conversation log panel showing recent AI interactions.
"""

import logging
import time
from collections import deque
from typing import Any, List, Optional

import cv2
import numpy as np
from PyQt6.QtCore import Qt, pyqtSlot
from PyQt6.QtGui import QAction, QImage, QKeySequence, QPixmap, QFont, QColor, QPalette
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from config import CAMERA_HEIGHT, CAMERA_WIDTH, WINDOW_TITLE
from core.types import ObjectActivity, ObjectDetection, TrackedFace
from gui.desktop.hud import HudRenderer

logger = logging.getLogger(__name__)

# Maximum number of recent messages shown in the conversation panel.
_MAX_CONVERSATION_LINES = 10


class MainWindow(QMainWindow):
    """FaceVoice main window with video feed, HUD overlays, and conversation log.

    Slots:
        update_frame: Accepts a BGR numpy frame for display.
        update_faces: Accepts the latest list of TrackedFace objects.
        update_voice_status: Accepts a bool indicating voice connection.
        update_objects: Accepts the latest list of ObjectDetection objects.
        update_voice_speaking: Accepts a bool indicating if AI is speaking.
        update_ai_audio_level: Accepts (rms, peak) floats for AI output level.
        append_conversation: Accepts a role/content pair for the log.
    """

    def __init__(
        self,
        width: int = CAMERA_WIDTH,
        height: int = CAMERA_HEIGHT,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)

        self._display_width = width
        self._display_height = height
        self._faces: List[TrackedFace] = []
        self._objects: List[ObjectDetection] = []
        self._objects_updated_at: float = 0.0  # monotonic timestamp
        self._voice_connected = False
        self._voice_speaking = False
        self._fps = 0.0
        self._focused_object: Optional[ObjectDetection] = None
        self._pending_object_save: Optional[dict[str, str]] = None
        self._latest_frame: Optional[np.ndarray] = None

        # Audio levels for HUD waveforms.
        self._mic_rms = 0.0
        self._ai_rms = 0.0

        # Memory count (updated when available).
        self._memory_count = 0

        # Voice latency (ms).
        self._voice_latency_ms: float = 0.0

        # Voice thinking state.
        self._voice_thinking: bool = False

        # Reference to the ObjectTracker for label overrides.
        self._obj_tracker_ref = None
        self._on_object_action = None

        # FPS calculation state.
        self._frame_times: deque[float] = deque(maxlen=60)

        # Conversation history.
        self._conversation: deque[str] = deque()
        self._max_messages = _MAX_CONVERSATION_LINES

        # Streaming text accumulator for smooth display.
        self._current_response: str = ""
        self._current_response_dirty: bool = False

        # Track current pixmap to allow explicit deletion (avoid leak).
        self._current_pixmap: Optional[QPixmap] = None

        # ── HUD Renderer ──────────────────────────────────────────────
        self._hud = HudRenderer(width, height)
        self._boot_started = False

        self._setup_ui()
        self._setup_menu_bar()
        self._setup_status_bar()
        self._setup_shortcuts()
        self._apply_dark_theme()

        logger.info("MainWindow initialised  size=%dx%d", width, height)

    # ── UI setup ─────────────────────────────────────────────────

    def _setup_ui(self) -> None:
        """Build the widget tree."""
        self.setWindowTitle(WINDOW_TITLE)

        central = QWidget()
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        self._top_bar = QFrame()
        self._top_bar.setStyleSheet(
            "QFrame { background: #121a24; border: 1px solid #263342; border-radius: 10px; }"
        )
        top_layout = QHBoxLayout(self._top_bar)
        top_layout.setContentsMargins(14, 10, 14, 10)
        top_layout.setSpacing(16)

        self._title_label = QLabel("FaceVoice Assistant")
        self._title_label.setFont(QFont("Segoe UI Semibold", 14))
        self._title_label.setStyleSheet("color: #f1f5f9;")
        top_layout.addWidget(self._title_label)

        top_layout.addStretch(1)

        self._focus_summary = QLabel("Focus: waiting for object")
        self._focus_summary.setStyleSheet("color: #8ecdf8;")
        top_layout.addWidget(self._focus_summary)

        self._voice_state_label = QLabel("Voice offline")
        self._voice_state_label.setStyleSheet("color: #9ca3af;")
        top_layout.addWidget(self._voice_state_label)

        layout.addWidget(self._top_bar, stretch=0)

        content_layout = QHBoxLayout()
        content_layout.setSpacing(10)

        left_panel = QFrame()
        left_panel.setStyleSheet(
            "QFrame { background: #0f141b; border: 1px solid #22303f; border-radius: 12px; }"
        )
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(10)

        self._video_label = QLabel()
        self._video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video_label.setMinimumSize(self._display_width, self._display_height)
        self._video_label.setStyleSheet("background-color: #0a0f14; border-radius: 10px;")
        left_layout.addWidget(self._video_label, stretch=1)

        self._quick_actions = QFrame()
        quick_layout = QHBoxLayout(self._quick_actions)
        quick_layout.setContentsMargins(0, 0, 0, 0)
        quick_layout.setSpacing(8)
        self._action_buttons: dict[str, QPushButton] = {}
        actions = [
            ("What is this?", "what_is_this"),
            ("Track this", "track_this"),
            ("Save object", "save_object"),
            ("Rename (session)", "rename"),
            ("Retry vision", "retry_vision"),
            ("Show where", "show_where"),
            ("Confirm", "confirm_save"),
            ("Not this", "reject_save"),
        ]
        for title, action in actions:
            btn = QPushButton(title)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setMinimumHeight(38)
            btn.setStyleSheet(
                "QPushButton { background: #15202b; color: #e5eef7; border: 1px solid #2b3f52; "
                "border-radius: 8px; padding: 6px 12px; }"
                "QPushButton:hover { background: #1d2a37; }"
                "QPushButton:disabled { color: #66717c; border-color: #1f2833; }"
            )
            btn.clicked.connect(lambda checked=False, a=action: self._handle_object_action(a))
            self._action_buttons[action] = btn
            quick_layout.addWidget(btn)
        left_layout.addWidget(self._quick_actions, stretch=0)

        right_panel = QFrame()
        right_panel.setMinimumWidth(320)
        right_panel.setMaximumWidth(420)
        right_panel.setStyleSheet(
            "QFrame { background: #111827; border: 1px solid #263342; border-radius: 12px; }"
        )
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(12)

        focus_title = QLabel("Focused Object")
        focus_title.setFont(QFont("Segoe UI Semibold", 12))
        focus_title.setStyleSheet("color: #f8fafc;")
        right_layout.addWidget(focus_title)

        self._focus_preview = QLabel("No preview")
        self._focus_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._focus_preview.setMinimumHeight(150)
        self._focus_preview.setStyleSheet(
            "QLabel { background: #0b1220; color: #64748b; border: 1px dashed #334155; border-radius: 10px; }"
        )
        right_layout.addWidget(self._focus_preview)

        self._focus_name_label = QLabel("Waiting for object")
        self._focus_name_label.setFont(QFont("Segoe UI Semibold", 13))
        self._focus_name_label.setStyleSheet("color: #f8fafc;")
        right_layout.addWidget(self._focus_name_label)

        self._focus_meta_label = QLabel("No tracked object yet")
        self._focus_meta_label.setWordWrap(True)
        self._focus_meta_label.setStyleSheet("color: #cbd5e1;")
        right_layout.addWidget(self._focus_meta_label)

        self._confirmation_banner = QLabel("")
        self._confirmation_banner.setWordWrap(True)
        self._confirmation_banner.setStyleSheet(
            "QLabel { background: #172033; color: #f8fafc; border-radius: 8px; padding: 8px; }"
        )
        self._confirmation_banner.hide()
        right_layout.addWidget(self._confirmation_banner)

        activity_title = QLabel("Activity Timeline")
        activity_title.setFont(QFont("Segoe UI Semibold", 12))
        activity_title.setStyleSheet("color: #f8fafc;")
        right_layout.addWidget(activity_title)

        self._timeline_list = QListWidget()
        self._timeline_list.setStyleSheet(
            "QListWidget { background: #0b1220; color: #e2e8f0; border: 1px solid #243244; border-radius: 10px; }"
            "QListWidget::item { border-bottom: 1px solid #172130; padding: 8px 6px; }"
        )
        right_layout.addWidget(self._timeline_list, stretch=1)

        content_layout.addWidget(left_panel, stretch=3)
        content_layout.addWidget(right_panel, stretch=1)
        layout.addLayout(content_layout, stretch=1)

        total_height = self._display_height + 140
        self.resize(max(1180, self._display_width + 360), total_height)

    def _setup_status_bar(self) -> None:
        """Configure the bottom status bar."""
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)

        self._status_connection = QLabel("Camera: starting...")
        self._status_faces = QLabel("Faces: 0")
        self._status_fps = QLabel("FPS: --")
        self._voice_status_label = QLabel("Voice: Off")
        self._status_latency = QLabel("Latency: --")

        for label in (
            self._status_connection,
            self._status_faces,
            self._voice_status_label,
            self._status_latency,
            self._status_fps,
        ):
            label.setFont(QFont("Segoe UI", 9))
            label.setStyleSheet("color: #aaa; padding: 0 12px;")

        self._status_bar.addWidget(self._status_connection)
        self._status_bar.addWidget(self._status_faces)
        self._status_bar.addWidget(self._voice_status_label)
        self._status_bar.addWidget(self._status_latency)
        self._status_bar.addPermanentWidget(self._status_fps)

        self._status_bar.setStyleSheet(
            "QStatusBar { background-color: #111; border-top: 1px solid #333; }"
        )

    def _setup_menu_bar(self) -> None:
        """Create the menu bar with Camera and Help menus."""
        menu_bar = self.menuBar()
        menu_bar.setStyleSheet(
            "QMenuBar { background: #111; color: #ccc; }"
            "QMenuBar::item:selected { background: #333; }"
            "QMenu { background: #222; color: #ccc; border: 1px solid #444; }"
            "QMenu::item:selected { background: #444; }"
        )

        # Camera menu
        camera_menu = menu_bar.addMenu("&Camera")
        switch_action = QAction("&Switch Camera...", self)
        switch_action.setShortcut(QKeySequence("Ctrl+K"))
        switch_action.triggered.connect(self._show_camera_selector)
        camera_menu.addAction(switch_action)

        # Help menu
        help_menu = menu_bar.addMenu("&Help")
        about_action = QAction("&About FaceVoice", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    # Store callback for camera switching (set by app.py).
    _on_camera_switch = None

    def _show_camera_selector(self) -> None:
        """Show a dialog to pick a camera."""
        from gui.desktop.camera import CameraThread

        cameras = CameraThread.enumerate_cameras(max_check=5)
        if not cameras:
            QMessageBox.warning(self, "No Cameras", "No cameras detected.")
            return

        dlg = QDialog(self)
        dlg.setWindowTitle("Select Camera")
        dlg.setMinimumWidth(350)
        dlg.setStyleSheet(
            "QDialog { background: #1a1a2e; color: #ccc; }"
            "QListWidget { background: #111; color: #eee; border: 1px solid #444; font-size: 13px; }"
            "QListWidget::item { padding: 8px; }"
            "QListWidget::item:selected { background: #336; }"
        )
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel("Available cameras:"))

        cam_list = QListWidget()
        for idx in cameras:
            item = QListWidgetItem(f"Camera {idx}")
            item.setData(Qt.ItemDataRole.UserRole, idx)
            cam_list.addItem(item)
        cam_list.setCurrentRow(0)
        layout.addWidget(cam_list)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            sel = cam_list.currentItem()
            if sel:
                cam_idx = sel.data(Qt.ItemDataRole.UserRole)
                if self._on_camera_switch:
                    self._on_camera_switch(cam_idx)

    def _setup_shortcuts(self) -> None:
        """Register keyboard shortcuts."""
        # F11 or F = toggle fullscreen
        fullscreen_action = QAction("Fullscreen", self)
        fullscreen_action.setShortcuts([QKeySequence("F11"), QKeySequence("F")])
        fullscreen_action.triggered.connect(self._toggle_fullscreen)
        self.addAction(fullscreen_action)

        # Escape = exit fullscreen
        esc_action = QAction("Exit Fullscreen", self)
        esc_action.setShortcut(QKeySequence("Escape"))
        esc_action.triggered.connect(self._exit_fullscreen)
        self.addAction(esc_action)

        # P = toggle performance overlay
        perf_action = QAction("Performance Overlay", self)
        perf_action.setShortcut(QKeySequence("P"))
        perf_action.triggered.connect(lambda: self._hud.toggle_perf_overlay())
        self.addAction(perf_action)

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _exit_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()

    def _show_about(self) -> None:
        """Show an About dialog with version and stats."""
        n_faces = len(self._faces)
        n_memories = self._memory_count
        QMessageBox.about(
            self,
            "About FaceVoice",
            f"<h2>FaceVoice v2.0</h2>"
            f"<p>AI-Powered Visual Assistant with Jarvis-style HUD</p>"
            f"<p><b>Models:</b> InsightFace buffalo_l + YOLOv8n + GPT-4o Realtime</p>"
            f"<p><b>Faces in view:</b> {n_faces}<br>"
            f"<b>Memories stored:</b> {n_memories}</p>"
            f"<p><b>Shortcuts:</b><br>"
            f"F11 / F — Toggle fullscreen<br>"
            f"Esc — Exit fullscreen</p>"
            f"<hr><p><small>Built with PyQt6 + OpenCV + OpenAI</small></p>"
        )

    def _apply_dark_theme(self) -> None:
        """Apply a dark colour palette to the window."""
        palette = QPalette()
        palette.setColor(QPalette.ColorRole.Window, QColor(17, 17, 17))
        palette.setColor(QPalette.ColorRole.WindowText, QColor(220, 220, 220))
        palette.setColor(QPalette.ColorRole.Base, QColor(26, 26, 46))
        palette.setColor(QPalette.ColorRole.Text, QColor(220, 220, 220))
        self.setPalette(palette)

    # ── public slots ─────────────────────────────────────────────

    @pyqtSlot(np.ndarray)
    def update_frame(self, frame: np.ndarray) -> None:
        """Display a new BGR frame with HUD overlays.

        This slot should be connected to the camera or processor output.
        The HUD renderer draws all overlays (face reticles, object labels,
        audio waveforms, corner stats, etc.) onto the frame.

        Args:
            frame: HxWx3 uint8 BGR image from the camera.
        """
        self._latest_frame = frame.copy()
        # Track FPS.
        now = time.monotonic()
        self._frame_times.append(now)
        if len(self._frame_times) >= 2:
            elapsed = self._frame_times[-1] - self._frame_times[0]
            if elapsed > 0:
                self._fps = (len(self._frame_times) - 1) / elapsed

        # Start boot sequence on the very first frame.
        if not self._boot_started:
            self._boot_started = True
            self._hud.start_boot_sequence()

        # Expire stale object detections (>0.5s old).
        if self._objects and (time.monotonic() - self._objects_updated_at) > 1.0:
            self._objects = []

        # Draw HUD on every frame but skip expensive effects every other
        # frame to maintain 60fps on high-res cameras.
        display = frame.copy()
        self._hud.update(
            faces=self._faces,
            objects=self._objects,
            voice_speaking=self._voice_speaking,
            voice_thinking=self._voice_thinking,
            mic_rms=self._mic_rms,
            ai_rms=self._ai_rms,
            fps=self._fps,
            memory_count=self._memory_count,
            latency_ms=self._voice_latency_ms,
        )
        self._hud.draw(display)

        # Resize to display size in OpenCV (faster than Qt pixmap scaling).
        label_size = self._video_label.size()
        target_w, target_h = label_size.width(), label_size.height()
        h, w = display.shape[:2]
        if target_w > 0 and target_h > 0 and (w != target_w or h != target_h):
            # Maintain aspect ratio.
            scale = min(target_w / w, target_h / h)
            new_w, new_h = int(w * scale), int(h * scale)
            display = cv2.resize(display, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Convert BGR to RGB in-place.
        cv2.cvtColor(display, cv2.COLOR_BGR2RGB, dst=display)
        h, w, ch = display.shape
        bytes_per_line = ch * w
        q_image = QImage(display.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)

        # Explicitly delete the old pixmap to avoid memory leak.
        if self._current_pixmap is not None:
            del self._current_pixmap

        self._current_pixmap = QPixmap.fromImage(q_image)
        self._video_label.setPixmap(self._current_pixmap)
        if self._focused_object is not None:
            self._refresh_focus_preview()

        # Update status bar.
        self._status_fps.setText(f"FPS: {self._fps:.0f}")

    @pyqtSlot(list)
    def update_faces(self, faces: List[TrackedFace]) -> None:
        """Update the internal face list used for overlay drawing.

        Args:
            faces: Latest tracked faces from the face pipeline.
        """
        self._faces = faces
        self._status_faces.setText(f"Faces: {len(faces)}")

    @pyqtSlot(list)
    def update_objects(self, objects: List[ObjectDetection]) -> None:
        """Update the internal object list used for HUD drawing.

        Label overrides are now applied by the ObjectTracker in the
        processor thread, so objects arrive with their final labels.
        """
        self._objects = objects if objects else []
        self._objects_updated_at = time.monotonic()
        focused = next((obj for obj in self._objects if getattr(obj, "is_focus", False)), None)
        if focused is None and self._objects:
            focused = max(self._objects, key=lambda obj: (obj.focus_score, obj.confidence))
        self.update_focused_object(focused)

    @pyqtSlot(bool)
    def update_voice_status(self, connected: bool) -> None:
        """Update the voice connection indicator.

        Args:
            connected: True if the voice/AI backend is connected.
        """
        self._voice_connected = connected
        status_text = "Voice: connected" if connected else "Voice: disconnected"
        self._status_connection.setText(status_text)
        self._voice_state_label.setText("Voice listening" if connected else "Voice offline")

        if connected:
            self._voice_status_label.setText("Voice: Listening")
            self._voice_status_label.setStyleSheet("color: #00d4ff; padding: 0 12px;")
            self._hud.set_connection_state("connected")
        else:
            self._voice_status_label.setText("Voice: Off")
            self._voice_status_label.setStyleSheet("color: #aaa; padding: 0 12px;")
            self._hud.set_connection_state("disconnected")

    @pyqtSlot(bool)
    def update_voice_speaking(self, speaking: bool) -> None:
        """Update whether the AI is currently speaking.

        Args:
            speaking: True if AI voice is outputting audio.
        """
        self._voice_speaking = speaking
        if not speaking:
            # AI finished speaking -- finalize the streaming response line.
            self._finalize_response()

    @pyqtSlot(float, float)
    def update_ai_audio_level(self, rms: float, peak: float) -> None:
        """Update the AI audio output level for HUD waveform display.

        Args:
            rms: Root mean square level (0.0--1.0).
            peak: Peak level (0.0--1.0).
        """
        self._ai_rms = rms

    @pyqtSlot(float)
    def update_voice_latency(self, latency_s: float) -> None:
        """Update the voice round-trip latency."""
        ms = latency_s * 1000
        self._voice_latency_ms = ms
        self._status_latency.setText(f"Latency: {latency_s:.1f}s")
        if ms < 1500:
            self._status_latency.setStyleSheet("color: #00ff88; padding: 0 12px;")
        elif ms < 3000:
            self._status_latency.setStyleSheet("color: #ffb800; padding: 0 12px;")
        else:
            self._status_latency.setStyleSheet("color: #ff6464; padding: 0 12px;")

    @pyqtSlot(bool)
    def update_voice_thinking(self, thinking: bool) -> None:
        """Update whether the AI is currently processing a response."""
        self._voice_thinking = thinking

    @pyqtSlot(str)
    def update_camera_status(self, status: str) -> None:
        """Update the camera connection status text.

        Args:
            status: Human-readable status string.
        """
        self._status_connection.setText(f"Camera: {status}")

    @pyqtSlot(str, str)
    def append_conversation(self, role: str, content: str) -> None:
        """Append a message to the conversation log panel.

        For assistant messages, text deltas are accumulated into a
        single line that updates in-place for a smooth streaming look.
        Other roles are appended as complete lines immediately.

        Args:
            role: Message role (e.g. "user", "assistant", "system").
            content: The message text.
        """
        prefix_map = {"assistant": "AI", "user": "You", "system": "System"}
        prefix = prefix_map.get(role, role.capitalize())
        self._append_timeline_item(prefix, content, "info")

    def _finalize_response(self) -> None:
        """Finalize the current streaming response."""
        if self._current_response_dirty:
            self._current_response = ""
            self._current_response_dirty = False

    @pyqtSlot(str, str)
    def show_tool_call(self, tool_name: str, args_summary: str) -> None:
        """Show a tool call notification on the HUD.

        Args:
            tool_name: Name of the tool being called.
            args_summary: Short summary of the arguments.
        """
        # Friendly tool name mapping
        friendly = {
            "get_visible_faces": "Scanning faces",
            "save_new_person": "Saving person",
            "lookup_person": "Looking up person",
            "associate_name_with_face": "Linking face",
            "get_person_history": "Getting history",
            "remember": "Saving memory",
            "recall": "Searching memory",
            "get_session_history": "Session history",
            "describe_scene": "Analyzing scene",
            "get_objects": "Detecting objects",
            "analyze_image": "Analyzing image",
        }
        label = friendly.get(tool_name, tool_name)
        if args_summary:
            label = f"{label}: {args_summary[:40]}"
        self._hud.add_toast(label, icon=">", color=(255, 212, 0))  # cyan
        self._append_timeline_item("Tool", label, "info")

    @pyqtSlot(str, str)
    def show_tool_result(self, tool_name: str, summary: str) -> None:
        """Show a tool result notification on the HUD.

        Args:
            tool_name: Name of the tool that completed.
            summary: Short result summary.
        """
        # Color based on success/error
        if summary.startswith("Error"):
            color = (0, 100, 255)   # red/orange
            icon = "!"
        else:
            color = (136, 255, 0)   # green
            icon = "+"
        display = f"{summary[:50]}"
        self._hud.add_toast(display, icon=icon, color=color)
        self._append_timeline_item("Tool", f"{tool_name}: {display}", "success" if not summary.startswith("Error") else "error")

    @pyqtSlot(str)
    def show_memory_activity(self, activity: str) -> None:
        """Show memory system activity on the HUD."""
        self._hud.add_toast(activity, icon="*", color=(255, 136, 0))  # blue
        self._append_timeline_item("Memory", activity, "info")

    @pyqtSlot(str, str, str)
    def set_object_label_override(
        self, yolo_label: str, custom_label: str, track_id: str = ""
    ) -> None:
        """Override a YOLO label with a custom name from GPT-4o Vision.

        Forwards to the ObjectTracker which persists the override for
        the entire session. The green tracking box will show the custom
        label until the app is closed.
        """
        # Forward to the processor's object tracker if available.
        if self._obj_tracker_ref is not None:
            self._obj_tracker_ref.set_label_override(
                yolo_label, custom_label, track_id=track_id or None
            )

    @pyqtSlot(str, str, str)
    def show_ai_highlight(self, label: str, region: str, color_name: str) -> None:
        """Draw an AI-controlled highlight box on the HUD."""
        color_map = {
            "cyan": (255, 212, 0),
            "green": (136, 255, 0),
            "amber": (0, 184, 255),
            "blue": (255, 136, 0),
            "red": (0, 100, 255),
        }
        color = color_map.get(color_name, (255, 212, 0))
        bbox = None
        if region.startswith("bbox:"):
            try:
                _, coords = region.split(":", 1)
                x1, y1, x2, y2 = [int(v) for v in coords.split(",")]
                from core.types import BBox

                bbox = BBox(x1, y1, x2, y2)
                region = "center"
            except Exception:
                bbox = None
        self._hud.add_highlight(label, region=region, color=color, bbox=bbox)

    @pyqtSlot(str, str)
    def show_ai_notification(self, text: str, color_name: str) -> None:
        """Show an AI-controlled notification on the HUD."""
        color_map = {
            "cyan": (255, 212, 0),
            "green": (136, 255, 0),
            "amber": (0, 184, 255),
            "blue": (255, 136, 0),
            "red": (0, 100, 255),
        }
        color = color_map.get(color_name, (255, 212, 0))
        self._hud.add_toast(text, icon="*", color=color)
        status = "error" if color_name == "red" else "info"
        self._append_timeline_item("Assist", text, status)

    def show_person_recognized(self, face) -> None:
        """Show a welcome toast and face info card when a known face appears."""
        name = face.person_name or "Someone"
        score = int(face.match_score * 100) if face.match_score else 0
        self._hud.add_toast(
            f"Welcome back, {name} ({score}%)",
            icon="*",
            color=(255, 212, 0),  # cyan
        )
        # Show info card near the face.
        times_seen = getattr(face, "frame_count", 0)
        self._hud.show_face_card(name, times_seen, face.bbox)

    @pyqtSlot(object)
    def update_focused_object(self, obj: Optional[ObjectDetection]) -> None:
        """Update the focused object card and quick-action target."""
        self._focused_object = obj
        self._refresh_focus_card()

    @pyqtSlot(object)
    def append_object_activity(self, activity: Optional[ObjectActivity]) -> None:
        """Append an object-related timeline event."""
        if activity is None:
            return
        self._append_timeline_item("Object", activity.summary, activity.status)

    def _refresh_focus_card(self) -> None:
        obj = self._focused_object
        has_focus = obj is not None
        for action in ("what_is_this", "track_this", "save_object", "rename", "retry_vision", "show_where"):
            self._action_buttons[action].setEnabled(has_focus)

        has_pending = self._pending_object_save is not None
        self._action_buttons["confirm_save"].setEnabled(has_pending)
        self._action_buttons["reject_save"].setEnabled(has_pending)

        if obj is None:
            self._focus_summary.setText("Focus: waiting for object")
            self._focus_name_label.setText("Waiting for object")
            self._focus_meta_label.setText("No tracked object yet")
            self._focus_preview.setText("No preview")
            self._focus_preview.setPixmap(QPixmap())
            self._confirmation_banner.hide()
            return

        self._focus_summary.setText(f"Focus: {obj.display_label or obj.label}")
        self._focus_name_label.setText(obj.display_label or obj.label)
        self._focus_meta_label.setText(
            f"Track {obj.track_id or '-'}\n"
            f"Source: {obj.source_label or obj.label}\n"
            f"Status: {obj.identity_status} | Scope: {obj.persistence_scope}\n"
            f"Confidence: {obj.confidence:.2f} | Focus: {obj.focus_score:.2f}"
        )
        if has_pending:
            pending_name = self._pending_object_save.get("name", "")
            self._confirmation_banner.setText(
                f"Ready to save '{pending_name}'. Confirm to persist it, or reject to cancel."
            )
            self._confirmation_banner.show()
        else:
            self._confirmation_banner.hide()
        self._refresh_focus_preview()

    def _refresh_focus_preview(self) -> None:
        obj = self._focused_object
        if obj is None or self._latest_frame is None:
            return
        frame = self._latest_frame
        h, w = frame.shape[:2]
        x1 = max(0, obj.bbox.x1)
        y1 = max(0, obj.bbox.y1)
        x2 = min(w, obj.bbox.x2)
        y2 = min(h, obj.bbox.y2)
        if x2 <= x1 or y2 <= y1:
            return
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return
        preview = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        preview = cv2.resize(preview, (220, 140), interpolation=cv2.INTER_LINEAR)
        q_image = QImage(
            preview.data,
            preview.shape[1],
            preview.shape[0],
            preview.shape[1] * preview.shape[2],
            QImage.Format.Format_RGB888,
        )
        self._focus_preview.setPixmap(QPixmap.fromImage(q_image))
        self._focus_preview.setText("")

    def _append_timeline_item(self, category: str, text: str, status: str = "info") -> None:
        if not text:
            return
        timestamp = time.strftime("%H:%M:%S")
        item = QListWidgetItem(f"{timestamp}  [{category}] {text}")
        if status == "error":
            item.setForeground(QColor("#fda4af"))
        elif status == "warning":
            item.setForeground(QColor("#fde68a"))
        elif status == "success":
            item.setForeground(QColor("#86efac"))
        else:
            item.setForeground(QColor("#e2e8f0"))
        self._timeline_list.addItem(item)
        while self._timeline_list.count() > 80:
            self._timeline_list.takeItem(0)
        self._timeline_list.scrollToBottom()

    def _handle_object_action(self, action: str) -> None:
        if action in {"confirm_save", "reject_save"}:
            payload = dict(self._pending_object_save or {})
            if action == "reject_save":
                self._pending_object_save = None
                self._refresh_focus_card()
            if self._on_object_action is not None:
                self._on_object_action(action, payload)
            return

        obj = self._focused_object
        if obj is None:
            return

        payload: dict[str, Any] = {
            "track_id": obj.track_id or "",
            "label": obj.display_label or obj.label,
            "source_label": obj.source_label or obj.label,
        }

        if action in {"rename", "save_object"}:
            name, ok = QInputDialog.getText(
                self,
                "Object Name",
                "Name this object:",
                text=obj.display_label or obj.label,
            )
            if not ok or not name.strip():
                return
            payload["name"] = name.strip()
            if action == "save_object":
                self._pending_object_save = payload
                self._refresh_focus_card()
                self._append_timeline_item("Object", f"Pending save for '{payload['name']}'", "info")
                return

        if self._on_object_action is not None:
            self._on_object_action(action, payload)

    @pyqtSlot(str)
    def show_error(self, message: str) -> None:
        """Display an error in the status bar and conversation log.

        Args:
            message: Error description.
        """
        logger.error("GUI error: %s", message)
        self._status_connection.setText(f"Error: {message}")
        self._status_connection.setStyleSheet("color: #ff6b6b; padding: 0 12px;")
        self._append_timeline_item("Error", message, "error")
