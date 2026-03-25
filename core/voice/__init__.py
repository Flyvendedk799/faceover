"""Voice subsystem -- ties audio capture, playback, Realtime API,
tool execution, and AI scene context into a single manager.

Usage::

    from core.events import EventBus
    from core.db.repository import FaceRepository
    from core.voice import VoiceManager

    bus = EventBus()
    repo = FaceRepository(db_path)
    vm = VoiceManager(event_bus=bus, repository=repo)
    vm.start()       # spawns background asyncio loop
    vm.stop()        # tears everything down
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import threading
from typing import Any, Callable, Dict, List, Optional

import numpy as np

import config
from core.ai.context import SceneContextManager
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
    FACE_NEW_UNKNOWN,
    FACES_UPDATED,
    MOTION_DETECTED,
    OBJECTS_UPDATED,
    SCENE_UPDATED,
    VOICE_CONNECTED,
    VOICE_DISCONNECTED,
    VOICE_LATENCY,
    VOICE_SPEAKING,
    VOICE_THINKING,
    EventBus,
)
from core.types import MotionEvent, ObjectDetection, SceneState, TrackedFace
from core.voice.audio_capture import AudioCapture
from core.voice.audio_playback import AudioPlayback
from core.voice.realtime_session import RealtimeSession
from core.voice.tools import ALL_TOOLS, ToolExecutor

logger = logging.getLogger(__name__)


class VoiceManager:
    """Orchestrates the full voice pipeline.

    Internally runs an ``asyncio`` event loop on a dedicated daemon thread.
    All public methods are thread-safe and may be called from the GUI or
    vision threads.

    Parameters
    ----------
    event_bus : EventBus
        Application-wide event bus for publishing GUI-facing events.
    repository : FaceRepository
        Database access layer for tool execution.
    memory_manager : optional
        MemoryManager instance for cross-session memory.
    api_executor : optional
        ApiExecutor instance for custom API calls.
    api_tools : list[dict]
        Additional API tool definitions to merge into ALL_TOOLS.
    scene_analyzer : optional
        SceneAnalyzer instance for on-demand GPT-4o Vision analysis.
    get_frame : callable, optional
        Zero-arg callable that returns the current camera frame
        (np.ndarray) for vision tools.
    """

    def __init__(
        self,
        event_bus: EventBus,
        repository: FaceRepository,
        memory_manager: Optional[Any] = None,
        api_executor: Optional[Any] = None,
        api_tools: Optional[List[Dict[str, Any]]] = None,
        scene_analyzer: Optional[Any] = None,
        get_frame: Optional[Callable[[], Optional[np.ndarray]]] = None,
    ) -> None:
        self._bus = event_bus
        self._repo = repository
        self._memory_manager = memory_manager
        self._api_executor = api_executor
        self._api_tools = api_tools or []
        self._scene_analyzer = scene_analyzer
        self._get_frame = get_frame

        # ── Sub-components (created on start) ─────────────────────────
        self._capture: Optional[AudioCapture] = None
        self._playback: Optional[AudioPlayback] = None
        self._session: Optional[RealtimeSession] = None
        self._tools: Optional[ToolExecutor] = None
        self._context: SceneContextManager = SceneContextManager()

        # ── Async plumbing ────────────────────────────────────────────
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._tasks: list[asyncio.Task] = []

        # Queue for mic audio chunks that need to be forwarded to the
        # Realtime API from the PyAudio callback thread.
        # Created inside _async_main() so it belongs to the correct event loop.
        self._audio_send_queue: Optional[asyncio.Queue[bytes]] = None

        # Buffer for accumulating text deltas before logging to memory.
        self._response_text_buffer: str = ""

        # Background thread pool for non-blocking memory operations.
        self._bg_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="memory-bg",
        )

        # Subscribe to face updates from the vision pipeline.
        self._sub_tokens: list[tuple[str, int]] = []
        self._sub_tokens.append(
            (FACES_UPDATED, self._bus.subscribe(FACES_UPDATED, self._on_faces_updated))
        )
        # Subscribe to object and motion events.
        self._sub_tokens.append(
            (OBJECTS_UPDATED, self._bus.subscribe(OBJECTS_UPDATED, self._on_objects_updated))
        )
        self._sub_tokens.append(
            (MOTION_DETECTED, self._bus.subscribe(MOTION_DETECTED, self._on_motion_detected))
        )

    # ================================================================ public

    def start(self) -> None:
        """Spin up the voice pipeline on a background thread."""
        if self._running:
            logger.warning("VoiceManager already running")
            return

        self._running = True

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop, name="voice-manager", daemon=True
        )
        self._thread.start()
        logger.info("VoiceManager started")

    def stop(self) -> None:
        """Tear down all voice components."""
        if not self._running:
            return

        self._running = False

        # End memory session if active.
        if self._memory_manager is not None:
            try:
                self._memory_manager.end_session()
            except Exception:
                logger.exception("Error ending memory session")

        # Stop audio devices (thread-safe).
        if self._capture is not None:
            self._capture.stop()
        if self._playback is not None:
            self._playback.stop()

        # Cancel tracked async tasks.
        if self._loop is not None and not self._loop.is_closed():
            for task in self._tasks:
                self._loop.call_soon_threadsafe(task.cancel)

        # Cancel the async loop.
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)

        if self._thread is not None:
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                logger.warning("Voice manager thread did not stop within timeout")
            self._thread = None

        if self._loop is not None:
            self._loop.close()
            self._loop = None

        self._tasks.clear()
        self._audio_send_queue = None

        # Shut down background memory thread pool — wait briefly for in-flight work.
        self._bg_executor.shutdown(wait=True, cancel_futures=True)

        # Unsubscribe all EventBus tokens.
        for event_type, token in self._sub_tokens:
            try:
                self._bus.unsubscribe(token, event_type=event_type)
            except Exception:
                pass
        self._sub_tokens.clear()

        logger.info("VoiceManager stopped")

    @property
    def is_running(self) -> bool:
        return self._running

    # ================================================================ internals

    def _run_loop(self) -> None:
        """Entry point for the background thread -- runs the async loop."""
        assert self._loop is not None
        asyncio.set_event_loop(self._loop)

        try:
            self._loop.run_until_complete(self._async_main())
        except Exception:
            logger.exception("Voice manager async loop crashed")
        finally:
            self._running = False

    async def _async_main(self) -> None:
        """Top-level async orchestration."""

        # Create the queue on the running event loop.
        self._audio_send_queue = asyncio.Queue()

        # 0. Start memory session ──────────────────────────────────────
        memory_context = ""
        if self._memory_manager is not None:
            try:
                self._memory_manager.start_session()
                self._memory_manager.load_from_db()
                logger.info("Memory session started")
            except Exception:
                logger.exception("Failed to start memory session")

        # 1. Create components ──────────────────────────────────────────
        self._playback = AudioPlayback(on_level=self._on_ai_audio_level)
        self._playback.start()

        self._session = RealtimeSession(
            api_key=config.OPENAI_API_KEY,
            model=config.REALTIME_MODEL,
        )
        self._session.on_audio = self._on_session_audio
        self._session.on_text = self._on_session_text
        self._session.on_user_transcript = self._on_user_transcript
        self._session.on_tool_call = self._on_session_tool_call
        self._session.on_connected = self._on_session_connected
        self._session.on_disconnected = self._on_session_disconnected
        self._session.on_speech_started = self._on_voice_speaking_started
        self._session.on_speech_ended = self._on_voice_speaking_ended
        self._session.on_input_speech_started = self._on_barge_in
        self._session.on_thinking_started = self._on_voice_thinking_started
        self._session.on_thinking_ended = self._on_voice_thinking_ended
        self._session.on_latency = self._on_voice_latency

        self._tools = ToolExecutor(
            repository=self._repo,
            get_scene=self._context.get_current_scene,
            on_person_saved=self._on_person_saved,
            memory_manager=self._memory_manager,
            scene_analyzer=self._scene_analyzer,
            api_executor=self._api_executor,
            get_frame=self._get_frame,
            on_highlight=self._on_ai_highlight,
            on_notification=self._on_ai_notification,
        )
        self._tools._on_label_override = self._on_ai_label_override

        self._capture = AudioCapture(on_audio=self._on_mic_audio)

        # 2. Build tool list (merge built-in + API tools) ──────────────
        merged_tools = list(ALL_TOOLS) + list(self._api_tools)

        # 3. Build initial prompt with memory context ──────────────────
        scene = self._context.get_current_scene()
        if self._memory_manager is not None:
            try:
                memory_context = self._memory_manager.get_context_memories(scene)
                self._context.set_memory_context(memory_context)
            except Exception:
                logger.exception("Failed to get memory context")

        from core.ai.prompts import get_system_prompt
        initial_prompt = get_system_prompt(
            scene.describe(),
            memory_context=memory_context,
        )

        # 4. Connect to Realtime API ────────────────────────────────────
        try:
            await self._session.connect()
        except Exception:
            logger.exception("Failed to connect to Realtime API")
            self._bus.publish(VOICE_DISCONNECTED)
            return

        # Send initial session configuration.
        try:
            await self._session.update_session(initial_prompt, merged_tools)
        except Exception as exc:
            err_msg = str(exc).lower()
            if "invalid_api_key" in err_msg or "api_key" in err_msg:
                logger.error("Invalid OpenAI API key — voice disabled. Check your .env file.")
            else:
                logger.exception("Failed to configure Realtime session")
            self._bus.publish(VOICE_DISCONNECTED)
            return

        # 5. Start mic capture ──────────────────────────────────────────
        self._capture.start()

        # 6. Run concurrent tasks ───────────────────────────────────────
        self._tasks = [
            asyncio.ensure_future(self._session.run()),
            asyncio.ensure_future(self._audio_sender_task()),
            asyncio.ensure_future(self._scene_update_task()),
            asyncio.ensure_future(self._proactive_trigger_task()),
        ]

        try:
            await asyncio.gather(*self._tasks)
        except asyncio.CancelledError:
            logger.info("Voice manager tasks cancelled")

    # ─────────────────────────────────── async tasks

    async def _audio_sender_task(self) -> None:
        """Drain the mic-audio queue and forward chunks to the session."""
        chunks_sent = 0
        while self._running:
            try:
                chunk = await asyncio.wait_for(
                    self._audio_send_queue.get(), timeout=0.5
                )
                if self._session is not None and self._session.is_connected:
                    await self._session.send_audio(chunk)
                    chunks_sent += 1
                    if chunks_sent == 1:
                        logger.info("First audio chunk sent to Realtime API")
                    elif chunks_sent % 500 == 0:
                        logger.debug("Audio chunks sent: %d", chunks_sent)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error in audio sender task")

    async def _scene_update_task(self) -> None:
        """Periodically check for scene changes and push updated prompts."""
        # Build merged tools once for reuse.
        merged_tools = list(ALL_TOOLS) + list(self._api_tools)

        while self._running:
            await asyncio.sleep(config.SCENE_UPDATE_INTERVAL_S)
            try:
                # Refresh memory context periodically.
                if self._memory_manager is not None:
                    try:
                        scene = self._context.get_current_scene()
                        mem_ctx = self._memory_manager.get_context_memories(scene)
                        self._context.set_memory_context(mem_ctx)
                    except Exception:
                        logger.exception("Failed to refresh memory context")

                new_prompt = self._context.get_update_if_changed()
                if new_prompt and self._session and self._session.is_connected:
                    await self._session.update_session(new_prompt, merged_tools)
                    logger.debug("Pushed scene update to Realtime API")

                    # Publish scene event for GUI.
                    scene = self._context.get_current_scene()
                    self._bus.publish(SCENE_UPDATED, scene)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error in scene update task")

    async def _proactive_trigger_task(self) -> None:
        """Watch for unknown faces that have been visible long enough
        and nudge the AI to mention them."""
        while self._running:
            await asyncio.sleep(1.0)
            try:
                unannounced = self._context.get_unannounced_unknown_faces()
                for face in unannounced:
                    if face.seconds_visible >= config.FACE_UNKNOWN_TIMEOUT_S:
                        if self._session and self._session.is_connected:
                            msg = (
                                f"[System notice] An unknown person (face "
                                f"#{face.track_id}) has been visible for "
                                f"{face.seconds_visible:.0f} seconds. Consider "
                                f"letting the user know and asking if they want "
                                f"to save this person."
                            )
                            await self._session.send_text_message(msg)
                            logger.info(
                                "Proactive trigger sent for face %s", face.track_id
                            )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error in proactive trigger task")

    # ─────────────────────────────────── callbacks from AudioCapture

    def _on_mic_audio(self, chunk: bytes) -> None:
        """Called on the PyAudio thread -- enqueue for async sending."""
        if self._loop is None or not self._running or self._audio_send_queue is None:
            return
        try:
            self._loop.call_soon_threadsafe(self._audio_send_queue.put_nowait, chunk)
        except Exception:
            pass  # queue full or loop closed -- drop the chunk

    # ─────────────────────────────────── callbacks from RealtimeSession

    def _on_session_audio(self, pcm_bytes: bytes) -> None:
        """AI response audio -- forward to playback."""
        if self._playback is not None:
            self._playback.enqueue(pcm_bytes)

    def _on_session_text(self, text: str) -> None:
        """AI response transcript delta -- publish for GUI captions.

        Text deltas are buffered and only logged to the memory manager
        when the response finishes (on_speech_ended), preventing the
        memory system from flooding the OpenAI API with one embedding
        call per tiny delta.
        """
        self._bus.publish(AI_RESPONSE_TEXT, text)

        # Buffer deltas; they will be flushed in _on_voice_speaking_ended.
        if not hasattr(self, "_response_text_buffer"):
            self._response_text_buffer = ""
        self._response_text_buffer += text

    def _on_user_transcript(self, transcript: str) -> None:
        """User speech was transcribed by the Realtime API."""
        self._bus.publish(AI_USER_TRANSCRIPT, transcript)

    def _on_session_tool_call(
        self, call_id: str, tool_name: str, arguments_json: str
    ) -> None:
        """AI wants to call a tool -- execute and return the result."""
        self._bus.publish(AI_TOOL_CALLED, {"tool": tool_name, "args": arguments_json})

        try:
            args = json.loads(arguments_json) if arguments_json else {}
        except json.JSONDecodeError:
            args = {}
            logger.warning("Malformed tool arguments: %s", arguments_json)

        if self._tools is None:
            result = json.dumps({"error": "Tool executor not initialised"})
        else:
            result = self._tools.execute(tool_name, args)

        logger.info("Tool %s result: %s", tool_name, result[:200])

        # Publish tool result for GUI notification.
        try:
            result_data = json.loads(result)
            # Build a short summary for the HUD notification.
            if "error" in result_data:
                summary = f"Error: {result_data['error'][:60]}"
            elif "success" in result_data:
                summary = result_data.get("message", "Done")[:60]
            elif "scene" in result_data:
                summary = "Scene updated"
            elif "results" in result_data:
                summary = f"{result_data.get('count', len(result_data['results']))} results"
            elif "description" in result_data:
                summary = result_data["description"][:60]
            else:
                summary = "OK"
        except (json.JSONDecodeError, TypeError):
            summary = result[:60]
        self._bus.publish(AI_TOOL_RESULT, {"tool": tool_name, "summary": summary})

        # Schedule the async send on the event loop.
        if self._loop is not None and self._session is not None:
            asyncio.run_coroutine_threadsafe(
                self._session.send_tool_result(call_id, result),
                self._loop,
            )

    def _on_session_connected(self) -> None:
        self._bus.publish(VOICE_CONNECTED)
        self._bus.publish(AI_NOTIFICATION, {"text": "Connected", "color": "green"})
        logger.info("Voice session connected")

    def _on_session_disconnected(self) -> None:
        self._bus.publish(VOICE_DISCONNECTED)
        self._bus.publish(AI_NOTIFICATION, {"text": "Reconnecting...", "color": "amber"})
        logger.info("Voice session disconnected")

    # ─────────────────────────────────── callbacks from RealtimeSession (new)

    def _on_ai_label_override(self, yolo_label: str, custom_label: str) -> None:
        """Override a YOLO label with a specific name from GPT-4o Vision."""
        self._bus.publish(AI_LABEL_OVERRIDE, {
            "yolo_label": yolo_label, "custom_label": custom_label,
        })
        logger.info("Label override: '%s' → '%s'", yolo_label, custom_label)

    def _on_ai_highlight(self, label: str, region: str, color: str) -> None:
        """AI wants to draw a highlight on the HUD."""
        self._bus.publish(AI_HIGHLIGHT, {"label": label, "region": region, "color": color})

    def _on_ai_notification(self, text: str, color: str) -> None:
        """AI wants to show a notification on the HUD."""
        self._bus.publish(AI_NOTIFICATION, {"text": text, "color": color})

    def _on_barge_in(self) -> None:
        """User started speaking while AI was responding -- interrupt playback."""
        if self._playback is not None:
            self._playback.interrupt()
        logger.debug("Barge-in: playback interrupted")

    def _on_voice_thinking_started(self) -> None:
        """AI is processing user input."""
        self._bus.publish(VOICE_THINKING, True)

    def _on_voice_thinking_ended(self) -> None:
        """AI has finished processing."""
        self._bus.publish(VOICE_THINKING, False)

    def _on_voice_speaking_started(self) -> None:
        """AI voice output started."""
        self._bus.publish(VOICE_SPEAKING, True)

    def _on_voice_speaking_ended(self) -> None:
        """AI voice output ended -- flush buffered text to memory."""
        self._bus.publish(VOICE_SPEAKING, False)

        # Flush accumulated response text to memory on a background thread
        # so the blocking embedding API call doesn't stall the voice pipeline.
        buffered = getattr(self, "_response_text_buffer", "")
        if buffered and self._memory_manager is not None:
            text = buffered  # capture for closure
            self._bg_executor.submit(self._log_memory_bg, "assistant", text)
        self._response_text_buffer = ""

    def _log_memory_bg(self, role: str, text: str) -> None:
        """Background thread: log a conversation turn to memory."""
        try:
            self._memory_manager.log_conversation_turn(role, text)
        except Exception:
            logger.debug("Failed to log %s turn to memory", role)

    def _on_voice_latency(self, latency_s: float) -> None:
        """Latency measurement from user speech stop to first AI audio."""
        self._bus.publish(VOICE_LATENCY, latency_s)
        logger.debug("Voice latency: %.3fs", latency_s)

    def _on_ai_audio_level(self, rms: float, peak: float) -> None:
        """AI audio output level -- publish for HUD waveform."""
        self._bus.publish(AI_LEVEL, (rms, peak))

    # ─────────────────────────────────── callbacks from EventBus

    def _on_faces_updated(self, faces: Optional[List[TrackedFace]]) -> None:
        """Vision pipeline published a new face list."""
        if faces is not None:
            self._context.update_faces(faces)

    def _on_objects_updated(self, objects: Optional[List[ObjectDetection]]) -> None:
        """Vision pipeline published a new object list."""
        if objects is not None:
            self._context.update_objects(objects)

    def _on_motion_detected(self, event: Optional[MotionEvent]) -> None:
        """Vision pipeline detected motion."""
        if event is not None:
            self._context.update_motion(event)

    # ─────────────────────────────────── callbacks from ToolExecutor

    def _on_person_saved(self, track_id: str, person_id: int, name: str) -> None:
        """A tool saved or associated a face -- update live track + matcher."""
        self._context.mark_announced(track_id)

        # Publish an event so app.py can update the live tracker + matcher.
        self._bus.publish("_internal_person_saved", {
            "track_id": track_id,
            "person_id": person_id,
            "name": name,
        })
        logger.info("Person saved via tool: %s (id=%d, track=%s)", name, person_id, track_id)
