"""Voice subsystem tying audio, Realtime API, tools, and scene context together."""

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
    AI_TOOL_CALLED,
    AI_TOOL_RESULT,
    AI_USER_TRANSCRIPT,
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
from core.types import MotionEvent, ObjectDetection, TrackedFace
from core.voice.audio_capture import AudioCapture
from core.voice.audio_playback import AudioPlayback
from core.voice.realtime_session import RealtimeSession
from core.voice.tools import ALL_TOOLS, ToolExecutor

logger = logging.getLogger(__name__)


class VoiceManager:
    """Orchestrates the full voice pipeline."""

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

        self._capture: Optional[AudioCapture] = None
        self._playback: Optional[AudioPlayback] = None
        self._session: Optional[RealtimeSession] = None
        self._tools: Optional[ToolExecutor] = None
        self._context = SceneContextManager()

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._shutdown_complete = False
        self._tasks: list[asyncio.Task] = []
        self._shutdown_lock = threading.Lock()

        self._audio_send_queue: Optional[asyncio.Queue[bytes]] = None
        self._tool_call_queue: Optional[
            asyncio.Queue[Optional[tuple[str, str, Dict[str, Any]]]]
        ] = None

        self._response_text_buffer = ""
        self._bg_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="memory-bg"
        )
        self._tool_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="tool-bg"
        )

        self._sub_tokens: list[tuple[str, int]] = [
            (FACES_UPDATED, self._bus.subscribe(FACES_UPDATED, self._on_faces_updated)),
            (OBJECTS_UPDATED, self._bus.subscribe(OBJECTS_UPDATED, self._on_objects_updated)),
            (MOTION_DETECTED, self._bus.subscribe(MOTION_DETECTED, self._on_motion_detected)),
        ]

    def start(self) -> None:
        if self._running:
            logger.warning("VoiceManager already running")
            return

        self._running = True
        self._shutdown_complete = False
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop, name="voice-manager", daemon=True
        )
        self._thread.start()
        logger.info("VoiceManager started")

    def stop(self) -> None:
        with self._shutdown_lock:
            if (
                not self._running
                and self._thread is None
                and self._loop is None
            ):
                return

            self._running = False
            if self._loop is not None and self._loop.is_running():
                try:
                    future = asyncio.run_coroutine_threadsafe(
                        self._shutdown_async(), self._loop
                    )
                    future.result(timeout=config.SHUTDOWN_TIMEOUT_S)
                except concurrent.futures.TimeoutError:
                    logger.error(
                        "Graceful voice shutdown exceeded %.1fs timeout",
                        config.SHUTDOWN_TIMEOUT_S,
                    )
                except Exception:
                    logger.exception("Graceful voice shutdown failed")

            if self._thread is not None:
                self._thread.join(timeout=config.SHUTDOWN_TIMEOUT_S)
                if self._thread.is_alive():
                    logger.warning("Voice manager thread did not stop within timeout")
                self._thread = None

            if self._loop is not None:
                self._loop.close()
                self._loop = None

            self._audio_send_queue = None
            self._tool_call_queue = None
            self._tasks.clear()

            self._bg_executor.shutdown(wait=True, cancel_futures=True)
            self._tool_executor.shutdown(wait=True, cancel_futures=True)

            if self._memory_manager is not None:
                try:
                    self._memory_manager.end_session()
                except Exception:
                    logger.exception("Error ending memory session")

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

    def _run_loop(self) -> None:
        assert self._loop is not None
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._async_main())
        except Exception:
            logger.exception("Voice manager async loop crashed")
        finally:
            self._running = False

    async def _async_main(self) -> None:
        self._audio_send_queue = asyncio.Queue()
        self._tool_call_queue = asyncio.Queue(maxsize=16)

        memory_context = ""
        if self._memory_manager is not None:
            try:
                self._memory_manager.start_session()
                self._memory_manager.load_from_db()
                logger.info("Memory session started")
            except Exception:
                logger.exception("Failed to start memory session")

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
        self._session.on_error = self._on_session_error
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

        merged_tools = list(ALL_TOOLS) + list(self._api_tools)
        scene = self._context.get_current_scene()
        if self._memory_manager is not None:
            try:
                memory_context = self._memory_manager.get_context_memories(scene)
                self._context.set_memory_context(memory_context)
            except Exception:
                logger.exception("Failed to get memory context")

        from core.ai.prompts import get_system_prompt

        initial_prompt = get_system_prompt(scene.describe(), memory_context=memory_context)

        try:
            await self._session.connect()
            await self._session.update_session(initial_prompt, merged_tools)
        except Exception as exc:
            self._bus.publish(VOICE_DISCONNECTED)
            self._bus.publish(
                AI_NOTIFICATION,
                {"text": "Voice unavailable: realtime connection failed", "color": "amber"},
            )
            logger.warning("Realtime session unavailable during startup: %s", exc)
            return

        self._capture.start()
        self._tasks = [
            asyncio.create_task(self._session.run(), name="realtime-run"),
            asyncio.create_task(self._audio_sender_task(), name="audio-sender"),
            asyncio.create_task(self._scene_update_task(), name="scene-update"),
            asyncio.create_task(self._proactive_trigger_task(), name="proactive-trigger"),
            asyncio.create_task(self._tool_worker_task(), name="tool-worker"),
        ]

        try:
            await asyncio.gather(*self._tasks)
        except asyncio.CancelledError:
            logger.info("Voice manager tasks cancelled")
        finally:
            await self._shutdown_async()

    async def _shutdown_async(self) -> None:
        if self._shutdown_complete:
            return
        self._shutdown_complete = True

        if self._capture is not None:
            self._capture.stop()

        if self._session is not None:
            try:
                await asyncio.wait_for(
                    self._session.disconnect(),
                    timeout=max(1.0, config.SHUTDOWN_TIMEOUT_S / 2),
                )
            except asyncio.TimeoutError:
                logger.warning("Realtime disconnect timed out during shutdown")
            except Exception:
                logger.debug("Realtime disconnect failed during shutdown", exc_info=True)

        if self._tool_call_queue is not None:
            try:
                self._tool_call_queue.put_nowait(None)
            except asyncio.QueueFull:
                pass

        if self._audio_send_queue is not None:
            try:
                self._audio_send_queue.put_nowait(b"")
            except asyncio.QueueFull:
                pass

        current = asyncio.current_task()
        for task in list(self._tasks):
            if task is not current and not task.done():
                task.cancel()
        other_tasks = [task for task in self._tasks if task is not current]
        if other_tasks:
            await asyncio.gather(*other_tasks, return_exceptions=True)

        if self._playback is not None:
            self._playback.stop()

    async def _audio_sender_task(self) -> None:
        chunks_sent = 0
        while self._running:
            try:
                chunk = await asyncio.wait_for(self._audio_send_queue.get(), timeout=0.5)
                if not chunk:
                    continue
                if self._session is not None and self._session.is_connected:
                    await self._session.send_audio(chunk)
                    chunks_sent += 1
                    if chunks_sent == 1:
                        logger.info("First audio chunk sent to Realtime API")
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error in audio sender task")

    async def _tool_worker_task(self) -> None:
        while self._running:
            try:
                item = await asyncio.wait_for(self._tool_call_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                raise

            if item is None:
                return

            call_id, tool_name, args = item
            if self._tools is None:
                result = json.dumps({"error": "Tool executor not initialised"})
            else:
                try:
                    result = await asyncio.wait_for(
                        self._tools.execute_async(
                            tool_name, args, executor=self._tool_executor
                        ),
                        timeout=config.TOOL_EXECUTION_TIMEOUT_S,
                    )
                except asyncio.TimeoutError:
                    result = json.dumps({"error": f"Tool '{tool_name}' timed out."})
                except Exception as exc:
                    logger.exception("Tool worker error")
                    result = json.dumps({"error": str(exc)})

            self._publish_tool_result(tool_name, result)
            if self._session is not None and self._session.is_connected:
                await self._session.send_tool_result(call_id, result)

    async def _scene_update_task(self) -> None:
        merged_tools = list(ALL_TOOLS) + list(self._api_tools)
        while self._running:
            await asyncio.sleep(config.SCENE_UPDATE_INTERVAL_S)
            try:
                if self._memory_manager is not None:
                    scene = self._context.get_current_scene()
                    mem_ctx = self._memory_manager.get_context_memories(scene)
                    self._context.set_memory_context(mem_ctx)

                new_prompt = self._context.get_update_if_changed()
                if new_prompt and self._session and self._session.is_connected:
                    await self._session.update_session(new_prompt, merged_tools)
                    self._bus.publish(SCENE_UPDATED, self._context.get_current_scene())
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error in scene update task")

    async def _proactive_trigger_task(self) -> None:
        while self._running:
            await asyncio.sleep(1.0)
            try:
                for face in self._context.get_unannounced_unknown_faces():
                    if (
                        face.seconds_visible >= config.FACE_UNKNOWN_TIMEOUT_S
                        and self._session
                        and self._session.is_connected
                    ):
                        msg = (
                            f"[System notice] An unknown person (face #{face.track_id}) "
                            f"has been visible for {face.seconds_visible:.0f} seconds."
                        )
                        await self._session.send_text_message(msg)
                        logger.info("Proactive trigger sent for face %s", face.track_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error in proactive trigger task")

    def _on_mic_audio(self, chunk: bytes) -> None:
        if self._loop is None or not self._running or self._audio_send_queue is None:
            return
        try:
            self._loop.call_soon_threadsafe(self._audio_send_queue.put_nowait, chunk)
        except Exception:
            pass

    def _on_session_audio(self, pcm_bytes: bytes) -> None:
        if self._playback is not None:
            self._playback.enqueue(pcm_bytes)

    def _on_session_text(self, text: str) -> None:
        self._bus.publish(AI_RESPONSE_TEXT, text)
        self._response_text_buffer += text

    def _on_user_transcript(self, transcript: str) -> None:
        self._bus.publish(AI_USER_TRANSCRIPT, transcript)

    def _on_session_tool_call(self, call_id: str, tool_name: str, arguments_json: str) -> None:
        self._bus.publish(AI_TOOL_CALLED, {"tool": tool_name, "args": arguments_json})
        try:
            args = json.loads(arguments_json) if arguments_json else {}
        except json.JSONDecodeError:
            logger.warning("Malformed tool arguments: %s", arguments_json)
            args = {}

        if self._loop is not None and self._tool_call_queue is not None:
            self._loop.call_soon_threadsafe(
                self._enqueue_tool_call, (call_id, tool_name, args)
            )

    def _enqueue_tool_call(self, item: tuple[str, str, Dict[str, Any]]) -> None:
        if self._tool_call_queue is None:
            return
        try:
            self._tool_call_queue.put_nowait(item)
        except asyncio.QueueFull:
            logger.warning("Tool queue full; dropping %s", item[1])

    def _publish_tool_result(self, tool_name: str, result: str) -> None:
        logger.info("Tool %s result: %s", tool_name, result[:200])
        try:
            result_data = json.loads(result)
            if "error" in result_data:
                summary = f"Error: {result_data['error'][:60]}"
            elif "success" in result_data:
                summary = result_data.get("message", "Done")[:60]
            elif "results" in result_data:
                summary = f"{result_data.get('count', len(result_data['results']))} results"
            elif "description" in result_data:
                summary = result_data["description"][:60]
            elif "analysis" in result_data:
                summary = result_data["analysis"][:60]
            else:
                summary = "OK"
        except (json.JSONDecodeError, TypeError):
            summary = result[:60]
        self._bus.publish(AI_TOOL_RESULT, {"tool": tool_name, "summary": summary})

    def _on_session_connected(self) -> None:
        self._bus.publish(VOICE_CONNECTED)
        self._bus.publish(AI_NOTIFICATION, {"text": "Connected", "color": "green"})
        logger.info("Voice session connected")

    def _on_session_disconnected(self) -> None:
        color = "amber" if self._running else "cyan"
        text = "Reconnecting..." if self._running else "Disconnected"
        self._bus.publish(VOICE_DISCONNECTED)
        self._bus.publish(AI_NOTIFICATION, {"text": text, "color": color})
        logger.info("Voice session disconnected")

    def _on_session_error(self, message: str) -> None:
        msg = (message or "Unknown voice error").strip()
        lowered = msg.lower()
        if "insufficient_quota" in lowered or "exceeded your current quota" in lowered:
            self._running = False
            if self._capture is not None:
                self._capture.stop()
            if self._session is not None and self._loop is not None and self._loop.is_running():
                try:
                    asyncio.run_coroutine_threadsafe(
                        self._session.disconnect(), self._loop
                    )
                except Exception:
                    logger.debug("Failed to disconnect realtime session after quota error", exc_info=True)
            self._bus.publish(VOICE_DISCONNECTED)
            self._bus.publish(
                AI_NOTIFICATION,
                {
                    "text": "Voice unavailable: OpenAI quota exceeded",
                    "color": "red",
                },
            )
            logger.warning("Voice disabled because OpenAI quota is exhausted")
            return

        self._bus.publish(
            AI_NOTIFICATION,
            {"text": f"Voice error: {msg[:80]}", "color": "amber"},
        )

    def _on_ai_label_override(
        self,
        yolo_label: str,
        custom_label: str,
        track_id: Optional[str] = None,
    ) -> None:
        self._bus.publish(
            AI_LABEL_OVERRIDE,
            {
                "yolo_label": yolo_label,
                "custom_label": custom_label,
                "track_id": track_id,
            },
        )
        logger.info("Label override: '%s' -> '%s'", yolo_label, custom_label)

    def _on_ai_highlight(self, label: str, region: str, color: str) -> None:
        self._bus.publish(AI_HIGHLIGHT, {"label": label, "region": region, "color": color})

    def _on_ai_notification(self, text: str, color: str) -> None:
        self._bus.publish(AI_NOTIFICATION, {"text": text, "color": color})

    def _on_barge_in(self) -> None:
        if self._playback is not None:
            self._playback.interrupt()
        logger.debug("Barge-in: playback interrupted")

    def _on_voice_thinking_started(self) -> None:
        self._bus.publish(VOICE_THINKING, True)

    def _on_voice_thinking_ended(self) -> None:
        self._bus.publish(VOICE_THINKING, False)

    def _on_voice_speaking_started(self) -> None:
        self._bus.publish(VOICE_SPEAKING, True)

    def _on_voice_speaking_ended(self) -> None:
        self._bus.publish(VOICE_SPEAKING, False)
        buffered = self._response_text_buffer
        if buffered and self._memory_manager is not None:
            self._bg_executor.submit(self._log_memory_bg, "assistant", buffered)
        self._response_text_buffer = ""

    def _log_memory_bg(self, role: str, text: str) -> None:
        try:
            self._memory_manager.log_conversation_turn(role, text)
        except Exception:
            logger.debug("Failed to log %s turn to memory", role)

    def _on_voice_latency(self, latency_s: float) -> None:
        self._bus.publish(VOICE_LATENCY, latency_s)
        logger.debug("Voice latency: %.3fs", latency_s)

    def _on_ai_audio_level(self, rms: float, peak: float) -> None:
        self._bus.publish(AI_LEVEL, (rms, peak))

    def _on_faces_updated(self, faces: Optional[List[TrackedFace]]) -> None:
        if faces is not None:
            self._context.update_faces(faces)

    def _on_objects_updated(self, objects: Optional[List[ObjectDetection]]) -> None:
        if objects is not None:
            self._context.update_objects(objects)

    def _on_motion_detected(self, event: Optional[MotionEvent]) -> None:
        if event is not None:
            self._context.update_motion(event)

    def _on_person_saved(self, track_id: str, person_id: int, name: str) -> None:
        self._context.mark_announced(track_id)
        self._bus.publish(
            "_internal_person_saved",
            {"track_id": track_id, "person_id": person_id, "name": name},
        )
        logger.info("Person saved via tool: %s (id=%d, track=%s)", name, person_id, track_id)
