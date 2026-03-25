"""Desktop application bootstrap for FaceVoice.

Wires together the camera, face pipeline, object/motion detection,
memory, APIs, HUD, GUI, and event bus into a single runnable application.
All heavy processing (camera capture, face recognition, object detection)
runs on dedicated QThreads so the GUI stays responsive.
"""

import logging
import sys
import threading
from enum import Enum
from queue import Full, Queue
from typing import List, Optional

import concurrent.futures

import numpy as np
from PyQt6.QtCore import QObject, QThread, pyqtSignal
from PyQt6.QtWidgets import QApplication

from config import (
    APIS_DIR,
    DB_PATH,
    EMBEDDING_MODEL,
    FACE_DETECT_INTERVAL,
    OBJECT_DETECT_INTERVAL,
    OBJECT_MIN_CONSECUTIVE,
    OPENAI_API_KEY,
)
from core.db.repository import FaceRepository
from core.events import (
    AI_HIGHLIGHT,
    AI_LABEL_OVERRIDE,
    AI_LEVEL,
    AI_NOTIFICATION,
    AI_RESPONSE_TEXT,
    AI_USER_TRANSCRIPT,
    AI_TOOL_CALLED,
    AI_TOOL_RESULT,
    FACES_UPDATED,
    MIC_LEVEL,
    MOTION_DETECTED,
    OBJECTS_UPDATED,
    VOICE_CONNECTED,
    VOICE_DISCONNECTED,
    VOICE_LATENCY,
    VOICE_SPEAKING,
    VOICE_THINKING,
    EventBus,
)
from core.face.pipeline import FacePipeline
from core.runtime_profile import RuntimeProfile, collect_startup_diagnostics
from core.types import MotionEvent, ObjectDetection, TrackedFace
from core.vision.object_tracker import ObjectTracker
from core.voice import VoiceManager
from gui.desktop.camera import CameraThread
from gui.desktop.main_window import MainWindow

logger = logging.getLogger(__name__)


class AppState(str, Enum):
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"


# ── Thread-safe bridge for EventBus → GUI ────────────────────────


class _VoiceEventBridge(QObject):
    """Marshals EventBus callbacks from the voice thread to the Qt GUI
    thread via auto-queued signals.

    Qt signals are thread-safe: when emitted from a non-GUI thread, Qt
    automatically queues them and delivers them on the GUI thread's event
    loop.  This avoids the crashes caused by directly modifying Qt
    widgets from the voice/asyncio thread.
    """

    voice_connected = pyqtSignal()
    voice_disconnected = pyqtSignal()
    ai_response_text = pyqtSignal(str)
    voice_speaking = pyqtSignal(bool)
    voice_thinking = pyqtSignal(bool)
    voice_latency = pyqtSignal(float)
    ai_level = pyqtSignal(float, float)
    objects_updated = pyqtSignal(list)
    tool_called = pyqtSignal(str, str)       # tool_name, args
    tool_result = pyqtSignal(str, str)       # tool_name, summary
    user_transcript = pyqtSignal(str)        # user speech text
    ai_highlight = pyqtSignal(str, str, str) # label, region, color
    ai_notification = pyqtSignal(str, str)   # text, color
    label_override = pyqtSignal(str, str, str)    # yolo_label, custom_label, track_id


# ── Face + object processor thread ────────────────────────────────


class FaceProcessorThread(QThread):
    """Runs the face pipeline (and optionally object/motion detection)
    on frames received from the camera.

    Frames are received via a bounded queue (size 1) so that the
    processor always works on the most recent frame and never falls
    behind.  When the queue is full the oldest frame is silently
    dropped.

    Signals:
        faces_ready: Emitted with the list of TrackedFace after each
            pipeline run.
        objects_ready: Emitted with the list of ObjectDetection after
            each YOLO detection pass.
        motion_ready: Emitted with a MotionEvent when significant
            motion is detected.
    """

    faces_ready = pyqtSignal(list)
    objects_ready = pyqtSignal(list)
    motion_ready = pyqtSignal(object)  # MotionEvent or None
    face_identified = pyqtSignal(object)  # TrackedFace (newly recognized)
    perf_ready = pyqtSignal(str, float)

    def __init__(
        self,
        pipeline: FacePipeline,
        object_detector=None,
        motion_detector=None,
        parent: Optional[QThread] = None,
    ) -> None:
        super().__init__(parent)
        self._pipeline = pipeline
        self._known_track_ids: set[str] = set()
        self._object_detector = object_detector
        self._motion_detector = motion_detector
        self._queue: Queue[Optional[np.ndarray]] = Queue(maxsize=8)
        self._running = False
        self._frame_count = 0

        # Dedicated object tracker for stable labels and smooth bboxes.
        self._obj_tracker = ObjectTracker()

        # Thread pool for parallel face+YOLO+motion detection.
        self._det_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=3, thread_name_prefix="det-pool",
        )

        # Vision Agent (set by app after creation).
        self._vision_agent = None

    # ── public API ────────────────────────────────────────────────

    def enqueue_frame(self, frame: np.ndarray) -> None:
        """Submit a frame for processing, dropping the oldest if full.

        This method is called from the camera thread's signal and must
        be non-blocking.

        Args:
            frame: HxWx3 uint8 BGR image.
        """
        # Drop old frame if queue is full (keep only the latest).
        try:
            self._queue.put_nowait(frame)
        except Full:
            try:
                self._queue.get_nowait()
            except Exception:
                pass
            try:
                self._queue.put_nowait(frame)
            except Full:
                pass  # Best-effort; skip this frame.

    def stop(self) -> None:
        """Signal the processor loop to stop.

        Call ``wait()`` afterwards to block until the thread finishes.
        """
        self._running = False
        # Unblock the queue.get() call.
        try:
            self._queue.put_nowait(None)
        except Full:
            pass

    @property
    def is_running(self) -> bool:
        """Whether the processing loop is currently active."""
        return self._running

    # ── QThread override ─────────────────────────────────────────

    def run(self) -> None:
        """Main processing loop -- runs on the worker thread."""
        self._running = True
        self._frame_count = 0
        logger.info("Face processor thread started")

        try:
            while self._running:
                frame = self._queue.get()  # Blocks until a frame arrives.

                if frame is None:
                    # Sentinel value: shutdown requested.
                    break

                try:
                    # ── Face pipeline (every frame) ───────────────────
                    import time as _time
                    _t0 = _time.perf_counter()
                    faces = self._pipeline.process_frame(frame)
                    self.perf_ready.emit("face_ms", (_time.perf_counter() - _t0) * 1000.0)
                    self.perf_ready.emit("queue", float(self._queue.qsize()))
                    self.faces_ready.emit(faces)

                    # ── Check for newly recognized faces ──────────────
                    for face in faces:
                        if face.is_known and face.track_id not in self._known_track_ids:
                            self._known_track_ids.add(face.track_id)
                            self.face_identified.emit(face)
                except Exception:
                    logger.exception("Face pipeline error")

                self._frame_count += 1

                # ── Object detection (every N frames, offset from face detection)
                # Face detection runs on frame_count%FACE_DETECT_INTERVAL==1,
                # so offset YOLO to frame_count%OBJECT_DETECT_INTERVAL==3
                # to avoid both running on the same frame.
                if (
                    self._object_detector is not None
                    and self._frame_count % OBJECT_DETECT_INTERVAL == 3
                ):
                    try:
                        import time as _time
                        _t0 = _time.perf_counter()
                        raw_objects = self._object_detector.detect(frame)
                        self.perf_ready.emit("yolo_ms", (_time.perf_counter() - _t0) * 1000.0)
                        if raw_objects:
                            labels = [f"{o.label}({o.confidence:.2f})" for o in raw_objects]
                            logger.debug("YOLO raw: %s", ", ".join(labels))
                        # Vision Agent: apply learned corrections + routing.
                        if self._vision_agent is not None:
                            raw_objects = self._vision_agent.process_detections(raw_objects)
                        stable_objects = self._obj_tracker.update(raw_objects)
                        self.objects_ready.emit(stable_objects)
                        # Run pending verification in background.
                        if self._vision_agent is not None:
                            self._vision_agent.run_verification()
                    except Exception:
                        logger.exception("Object detection error")

                # ── Motion detection (skip on face-detection frames to
                #    spread workload and reduce blocking spikes) ────────
                is_face_frame = (self._frame_count % FACE_DETECT_INTERVAL) == 1
                if self._motion_detector is not None and not is_face_frame:
                    try:
                        motion = self._motion_detector.detect(frame)
                        if motion is not None:
                            self.motion_ready.emit(motion)
                    except Exception:
                        logger.exception("Motion detection error")
        finally:
            self._running = False
            self._det_pool.shutdown(wait=True, cancel_futures=True)
            logger.info("Face processor thread stopped")

    @property
    def object_tracker(self) -> ObjectTracker:
        """Expose the object tracker for external label overrides."""
        return self._obj_tracker


# ── Application class ────────────────────────────────────────────


class FaceVoiceApp:
    """Bootstraps and wires together all desktop FaceVoice components.

    Usage::

        app = FaceVoiceApp()
        sys.exit(app.run())
    """

    def __init__(self) -> None:
        self._qt_app: Optional[QApplication] = None
        self._window: Optional[MainWindow] = None
        self._camera: Optional[CameraThread] = None
        self._processor: Optional[FaceProcessorThread] = None
        self._event_bus: Optional[EventBus] = None
        self._repository: Optional[FaceRepository] = None
        self._pipeline: Optional[FacePipeline] = None
        self._voice: Optional[VoiceManager] = None
        self._bridge: Optional[_VoiceEventBridge] = None
        self._sub_tokens: list[int] = []

        # New subsystem references.
        self._object_detector = None
        self._motion_detector = None
        self._scene_analyzer = None
        self._memory_manager = None
        self._api_executor = None

        # Current frame storage (thread-safe via lock).
        self._current_frame: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()
        self._runtime_profile = RuntimeProfile()
        self._state = AppState.STARTING

    # ── public API ────────────────────────────────────────────────

    def run(self) -> int:
        """Initialise all subsystems and start the Qt event loop.

        Returns:
            The Qt application exit code.
        """
        self._qt_app = QApplication(sys.argv)
        self._qt_app.setApplicationName("FaceVoice")
        self._qt_app.setStyle("Fusion")

        try:
            self._init_subsystems()
            self._connect_signals()
            self._start_threads()
            self._state = AppState.RUNNING

            self._window.show()  # type: ignore[union-attr]
            logger.info("FaceVoice desktop app started")

            exit_code = self._qt_app.exec()
        except Exception:
            logger.exception("Fatal error during startup")
            exit_code = 1
        finally:
            self._shutdown()

        return exit_code

    # ── frame accessor for vision tools ──────────────────────────

    def _get_current_frame(self) -> Optional[np.ndarray]:
        """Return the most recent camera frame (thread-safe)."""
        with self._frame_lock:
            if self._current_frame is not None:
                return self._current_frame.copy()
            return None

    def _store_frame(self, frame: np.ndarray) -> None:
        """Store the latest camera frame (called from camera signal)."""
        with self._frame_lock:
            self._current_frame = frame

    # ── initialisation ───────────────────────────────────────────

    def _init_subsystems(self) -> None:
        """Create all subsystem instances."""
        logger.info("Initialising subsystems...")

        # Event bus.
        self._event_bus = EventBus()

        # Database.
        self._repository = FaceRepository(DB_PATH)

        # Face pipeline (detector + encoder + matcher + tracker).
        self._pipeline = FacePipeline()
        self._pipeline.set_repository(self._repository)

        # Load known faces from the database into the matcher.
        n_loaded = self._pipeline.matcher.load_from_db(self._repository)
        logger.info("Loaded %d face embeddings from database", n_loaded)

        # Camera capture thread — auto-detect best camera.
        available_cams = CameraThread.enumerate_cameras(max_check=5)
        preferred_cam = self._runtime_profile.get("preferred_camera_index")
        if available_cams:
            cam_index = preferred_cam if preferred_cam in available_cams else available_cams[0]
            if 0 not in available_cams:
                logger.warning(
                    "Default camera 0 not available. Using camera %d.", cam_index
                )
        else:
            cam_index = 0  # fallback, will retry in camera thread
            logger.warning("No cameras detected — will retry on startup.")
        diag = collect_startup_diagnostics(
            available_cameras=available_cams,
            chosen_camera=cam_index,
            repository_path=DB_PATH,
            has_api_key=bool(OPENAI_API_KEY and OPENAI_API_KEY != "your-api-key-here"),
        )
        for key, value in diag.items():
            logger.info("startup.%s=%s", key, value)
        self._runtime_profile.set("last_runtime_provider", diag["runtime.provider"])
        if diag["runtime.provider"] == "cpu":
            self._runtime_profile.set("performance_mode", "safe")
        self._runtime_profile.save()
        self._camera = CameraThread(
            camera_index=cam_index,
            width=int(self._runtime_profile.get("camera_width", 640)),
            height=int(self._runtime_profile.get("camera_height", 480)),
            target_fps=int(self._runtime_profile.get("camera_fps", 30)),
        )

        # ── Object detector ───────────────────────────────────────
        try:
            from core.vision import ObjectDetector
            self._object_detector = ObjectDetector()
            logger.info("ObjectDetector created")
        except Exception:
            logger.exception("Failed to create ObjectDetector -- running without object detection")
            self._object_detector = None

        # ── Motion detector ───────────────────────────────────────
        try:
            from core.vision import MotionDetector
            self._motion_detector = MotionDetector()
            logger.info("MotionDetector created")
        except Exception:
            logger.exception("Failed to create MotionDetector -- running without motion detection")
            self._motion_detector = None

        # Face processor thread (now also handles objects + motion).
        self._processor = FaceProcessorThread(
            self._pipeline,
            object_detector=self._object_detector,
            motion_detector=self._motion_detector,
        )

        # ── Memory subsystem ──────────────────────────────────────
        has_api_key = OPENAI_API_KEY and OPENAI_API_KEY != "your-api-key-here"

        if has_api_key:
            try:
                from core.memory import FactExtractor, MemoryManager, TextEmbedder

                embedder = TextEmbedder(api_key=OPENAI_API_KEY, model=EMBEDDING_MODEL)
                extractor = FactExtractor(api_key=OPENAI_API_KEY)
                self._memory_manager = MemoryManager(
                    repository=self._repository,
                    embedder=embedder,
                    extractor=extractor,
                )
                logger.info("Memory subsystem created")
            except Exception:
                logger.exception("Failed to create memory subsystem -- running without memory")
                self._memory_manager = None
        else:
            logger.warning("No API key -- memory subsystem disabled")

        # ── API framework ─────────────────────────────────────────
        api_tools: list = []
        try:
            from core.apis import ApiExecutor, ApiLoader

            loader = ApiLoader()
            api_tool_defs, endpoint_map = loader.load_all(APIS_DIR)
            if endpoint_map:
                self._api_executor = ApiExecutor(endpoint_map=endpoint_map)
                api_tools = api_tool_defs
                logger.info(
                    "API framework loaded: %d tool(s) from %s",
                    len(api_tool_defs),
                    APIS_DIR,
                )
            else:
                logger.info("No API configs found in %s", APIS_DIR)
        except Exception:
            logger.exception("Failed to load API framework -- running without APIs")
            self._api_executor = None

        # ── Scene analyzer ────────────────────────────────────────
        if has_api_key:
            try:
                from core.vision import SceneAnalyzer

                self._scene_analyzer = SceneAnalyzer(api_key=OPENAI_API_KEY)
                logger.info("SceneAnalyzer created")
            except Exception:
                logger.exception("Failed to create SceneAnalyzer -- vision analysis disabled")
                self._scene_analyzer = None
        else:
            logger.warning("No API key -- scene analyzer disabled")

        # ── Vision Agent (agentic object perception) ─────────────
        try:
            from core.agents import VisionAgent

            self._vision_agent = VisionAgent(
                repository=self._repository,
                scene_analyzer=self._scene_analyzer,
                get_frame=self._get_current_frame,
            )
            # Wire into the processor thread.
            self._processor._vision_agent = self._vision_agent
            logger.info("VisionAgent created")
        except Exception:
            logger.exception("Failed to create VisionAgent")
            self._vision_agent = None

        # ── Goal Tracker (agentic monitoring) ────────────────────
        try:
            from core.agents import GoalTracker
            self._goal_tracker = GoalTracker()
            logger.info("GoalTracker created")
        except Exception:
            self._goal_tracker = None

        # ── Voice manager ─────────────────────────────────────────
        if has_api_key:
            try:
                self._voice = VoiceManager(
                    event_bus=self._event_bus,
                    repository=self._repository,
                    memory_manager=self._memory_manager,
                    api_executor=self._api_executor,
                    api_tools=api_tools,
                    scene_analyzer=self._scene_analyzer,
                    get_frame=self._get_current_frame,
                )
                logger.info("Voice manager created (API key found)")
            except Exception:
                logger.exception("Failed to create VoiceManager -- running face-only")
                self._voice = None
        else:
            logger.warning(
                "No OpenAI API key found -- voice features disabled. "
                "Set OPENAI_API_KEY in .env to enable."
            )

        # Main window.
        self._window = MainWindow()
        self._window.update_camera_status("starting...")

    def _connect_signals(self) -> None:
        """Wire Qt signals and EventBus subscriptions."""
        assert self._camera is not None
        assert self._processor is not None
        assert self._window is not None
        assert self._event_bus is not None

        # Camera -> Window (display raw frames with overlays).
        self._camera.frame_ready.connect(
            self._window.update_frame
        )

        # Camera -> Store current frame for vision tools.
        self._camera.frame_ready.connect(self._store_frame)

        # Camera -> Processor (feed frames for face recognition).
        self._camera.frame_ready.connect(
            self._processor.enqueue_frame
        )

        # Camera errors -> Window.
        self._camera.error_occurred.connect(self._window.show_error)

        # Processor -> Window (update face list for overlays).
        self._processor.faces_ready.connect(self._window.update_faces)

        # Processor -> EventBus (broadcast face updates to other subsystems).
        self._processor.faces_ready.connect(self._on_faces_updated)

        # Processor -> Window (newly recognized face toast).
        self._processor.face_identified.connect(
            lambda face: self._window.show_person_recognized(face)
        )

        # Processor -> Window + EventBus (object detection results).
        self._processor.objects_ready.connect(self._on_objects_detected)

        # Processor -> EventBus (motion detection results).
        self._processor.motion_ready.connect(self._on_motion_detected)
        self._processor.perf_ready.connect(self._window._hud.set_perf_timing)

        # ── Thread-safe bridge: EventBus → Qt signals → GUI ──────────
        #
        # EventBus callbacks run on the publishing thread (voice/asyncio).
        # Qt widgets must only be modified from the GUI thread.  The bridge
        # emits Qt signals (auto-queued across threads) that safely deliver
        # events to the MainWindow slots.
        self._bridge = _VoiceEventBridge()

        # Give MainWindow a reference to the ObjectTracker for label overrides.
        self._window._obj_tracker_ref = self._processor.object_tracker

        # Wire camera switching.
        self._window._on_camera_switch = self._switch_camera

        # Connect bridge signals to window slots.
        self._bridge.voice_connected.connect(
            lambda: self._window.update_voice_status(True))
        self._bridge.voice_disconnected.connect(
            lambda: self._window.update_voice_status(False))
        self._bridge.ai_response_text.connect(
            lambda text: self._window.append_conversation("assistant", text))
        self._bridge.user_transcript.connect(
            lambda text: self._window.append_conversation("user", text))
        self._bridge.objects_updated.connect(
            lambda objs: self._window.update_objects(objs))
        self._bridge.voice_speaking.connect(
            self._window.update_voice_speaking)
        self._bridge.voice_thinking.connect(
            self._window.update_voice_thinking)
        self._bridge.voice_latency.connect(
            self._window.update_voice_latency)
        self._bridge.ai_level.connect(
            self._window.update_ai_audio_level)
        self._bridge.tool_called.connect(
            self._window.show_tool_call)
        self._bridge.tool_result.connect(
            self._window.show_tool_result)
        self._bridge.ai_highlight.connect(
            self._window.show_ai_highlight)
        self._bridge.ai_notification.connect(
            self._window.show_ai_notification)
        self._bridge.label_override.connect(
            self._window.set_object_label_override)

        # Subscribe EventBus events → bridge signal emissions.
        # These lambdas run on the voice thread but only emit Qt signals
        # (which is thread-safe).
        self._sub_tokens.append(self._event_bus.subscribe(
            VOICE_CONNECTED, lambda _: self._bridge.voice_connected.emit()))
        self._sub_tokens.append(self._event_bus.subscribe(
            VOICE_DISCONNECTED, lambda _: self._bridge.voice_disconnected.emit()))
        self._sub_tokens.append(self._event_bus.subscribe(
            AI_RESPONSE_TEXT, lambda text: self._bridge.ai_response_text.emit(text)))
        self._sub_tokens.append(self._event_bus.subscribe(
            AI_USER_TRANSCRIPT, lambda text: self._bridge.user_transcript.emit(text)))
        self._sub_tokens.append(self._event_bus.subscribe(
            OBJECTS_UPDATED,
            lambda objs: self._bridge.objects_updated.emit(objs) if objs else None))
        self._sub_tokens.append(self._event_bus.subscribe(
            VOICE_SPEAKING, lambda s: self._bridge.voice_speaking.emit(s)))
        self._sub_tokens.append(self._event_bus.subscribe(
            VOICE_THINKING, lambda t: self._bridge.voice_thinking.emit(t)))
        self._sub_tokens.append(self._event_bus.subscribe(
            VOICE_LATENCY,
            lambda lat: self._bridge.voice_latency.emit(lat) if lat is not None else None))
        self._sub_tokens.append(self._event_bus.subscribe(
            AI_LEVEL,
            lambda lev: self._bridge.ai_level.emit(lev[0], lev[1]) if lev else None))
        self._sub_tokens.append(self._event_bus.subscribe(
            AI_TOOL_CALLED,
            lambda d: self._bridge.tool_called.emit(
                d.get("tool", ""), d.get("args", "")[:60]) if d else None))
        self._sub_tokens.append(self._event_bus.subscribe(
            AI_TOOL_RESULT,
            lambda d: self._bridge.tool_result.emit(
                d.get("tool", ""), d.get("summary", "")) if d else None))
        self._sub_tokens.append(self._event_bus.subscribe(
            AI_HIGHLIGHT,
            lambda d: self._bridge.ai_highlight.emit(
                d.get("label", ""), d.get("region", "center"),
                d.get("color", "cyan")) if d else None))
        self._sub_tokens.append(self._event_bus.subscribe(
            AI_NOTIFICATION,
            lambda d: self._bridge.ai_notification.emit(
                d.get("text", ""), d.get("color", "cyan")) if d else None))
        self._sub_tokens.append(self._event_bus.subscribe(
            AI_LABEL_OVERRIDE,
            lambda d: self._bridge.label_override.emit(
                d.get("yolo_label", ""), d.get("custom_label", ""),
                d.get("track_id", "")) if d else None))

        # Internal: when a person is saved/associated via voice, update the
        # live tracker faces AND the pipeline's matcher so the HUD shows
        # the name immediately and future tracks are recognized.
        def _on_person_saved_internal(data):
            if not data:
                return
            track_id = data.get("track_id")
            person_id = data.get("person_id")
            name = data.get("name")
            if not track_id or not person_id or not name:
                return

            # 1. Update the LIVE TrackedFace in the tracker.
            if self._pipeline:
                for face in self._pipeline.tracker.get_active():
                    if face.track_id == track_id:
                        face.person_id = person_id
                        face.person_name = name
                        face.is_new = False
                        logger.info(
                            "Live track %s updated: now '%s' (id=%d)",
                            track_id, name, person_id,
                        )
                        # 2. Add embedding to in-memory matcher.
                        if face.embedding is not None:
                            self._pipeline.matcher.add_embedding(
                                person_id, name, face.embedding, quality=0.8,
                            )
                        break

        self._sub_tokens.append(self._event_bus.subscribe(
            "_internal_person_saved", _on_person_saved_internal))

    def _start_threads(self) -> None:
        """Start background threads."""
        assert self._processor is not None
        assert self._camera is not None
        assert self._window is not None

        self._processor.start()
        self._camera.start()

        # Start voice (non-blocking -- runs on its own thread).
        if self._voice is not None:
            try:
                self._voice.start()
            except Exception:
                logger.exception("Failed to start VoiceManager -- voice unavailable")
                self._voice = None
                self._window.update_voice_status(False)
                self._window._voice_status_label.setText(
                    "Voice unavailable"
                )

        # Load known objects from DB and pre-populate label overrides.
        try:
            known_objects = self._repository.get_all_known_objects()
            for yolo_label, custom_name in known_objects:
                self._processor.object_tracker.set_label_override(
                    yolo_label, custom_name
                )
            if known_objects:
                logger.info(
                    "Loaded %d known object labels from database",
                    len(known_objects),
                )
        except Exception:
            logger.debug("Failed to load known objects", exc_info=True)

        # Wire VisionAgent callbacks to the event system.
        if self._vision_agent is not None:
            def _va_label_override(yolo_label, custom_label):
                self._event_bus.publish(AI_LABEL_OVERRIDE, {
                    "yolo_label": yolo_label, "custom_label": custom_label
                })
                self._processor.object_tracker.set_label_override(yolo_label, custom_label)

            def _va_notification(text, color="green"):
                self._event_bus.publish(AI_NOTIFICATION, {"text": text, "color": color})

            self._vision_agent._on_label_override = _va_label_override
            self._vision_agent._on_notification = _va_notification

        self._window.update_camera_status("connected")

    # ── signal handlers ──────────────────────────────────────────

    def _on_faces_updated(self, faces: List[TrackedFace]) -> None:
        """Forward face updates from the processor to the EventBus.

        Args:
            faces: Latest tracked face list from the pipeline.
        """
        if self._event_bus is not None:
            self._event_bus.publish(FACES_UPDATED, faces)

    def _on_objects_detected(self, objects: List[ObjectDetection]) -> None:
        """Forward object detections to the EventBus and window.

        Args:
            objects: Latest detected objects from YOLO.
        """
        if self._event_bus is not None:
            self._event_bus.publish(OBJECTS_UPDATED, objects)

    def _on_motion_detected(self, event: MotionEvent) -> None:
        """Forward motion events to the EventBus.

        Args:
            event: Motion event from the motion detector.
        """
        if self._event_bus is not None and event is not None:
            self._event_bus.publish(MOTION_DETECTED, event)

    # ── camera switching ────────────────────────────────────────

    def _switch_camera(self, camera_index: int) -> None:
        """Switch to a different camera at runtime."""
        if self._camera is None:
            return
        logger.info("Switching to camera %d", camera_index)
        self._camera.switch_camera(camera_index)
        self._runtime_profile.set("preferred_camera_index", camera_index)
        self._runtime_profile.save()
        if self._window is not None:
            self._window.update_camera_status(f"camera {camera_index}")

    # ── shutdown ─────────────────────────────────────────────────

    def _shutdown(self) -> None:
        """Cleanly stop all threads and release resources."""
        logger.info("Shutting down FaceVoice desktop app...")
        self._state = AppState.STOPPING

        # 1. Stop voice pipeline first (graceful WebSocket close).
        if self._voice is not None:
            try:
                self._voice.stop()
            except Exception:
                logger.exception("Error stopping voice manager")

        # 2. Stop camera capture.
        if self._camera is not None:
            self._camera.stop()
            if not self._camera.wait(5000):
                logger.warning("Camera thread did not stop in time; terminating")
                self._camera.terminate()

        # 3. Stop face processor.
        if self._processor is not None:
            self._processor.stop()
            if not self._processor.wait(5000):
                logger.warning("Processor thread did not stop in time; terminating")
                self._processor.terminate()

        # 4. Unsubscribe all EventBus tokens.
        if self._event_bus is not None:
            for token in self._sub_tokens:
                try:
                    self._event_bus.unsubscribe(token)
                except Exception:
                    logger.exception("Error unsubscribing token %d", token)
            self._sub_tokens.clear()

        # 5. Close face pipeline (releases ONNX models).
        if self._pipeline is not None:
            try:
                self._pipeline.close()
            except Exception:
                logger.exception("Error closing face pipeline")

        # 6. Close object detector.
        if self._object_detector is not None:
            try:
                self._object_detector.close()
            except Exception:
                logger.exception("Error closing object detector")

        # 7. Close scene analyzer.
        if self._scene_analyzer is not None:
            try:
                self._scene_analyzer.close()
            except Exception:
                logger.exception("Error closing scene analyzer")

        # 8. Close database.
        if self._repository is not None:
            try:
                self._repository.close()
            except Exception:
                logger.exception("Error closing repository")

        self._state = AppState.STOPPED
        logger.info("Shutdown complete")


# ── Entry point ──────────────────────────────────────────────────


def main() -> None:
    """Console entry point for the FaceVoice desktop application."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(name)-30s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
    )

    app = FaceVoiceApp()
    sys.exit(app.run())


if __name__ == "__main__":
    main()
