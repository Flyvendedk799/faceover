"""OpenAI Realtime API WebSocket client.

Manages the full lifecycle of a Realtime API session: connection,
session configuration, audio streaming, and event dispatch.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import time
from typing import Any, Callable, Dict, List, Optional

import websockets
import websockets.exceptions

import config

logger = logging.getLogger(__name__)

# ── Callback type aliases ─────────────────────────────────────────────────
AudioCallback = Callable[[bytes], None]           # raw PCM16 bytes
TextCallback = Callable[[str], None]              # transcript text
ToolCallCallback = Callable[[str, str, str], None]  # call_id, tool_name, arguments_json
LifecycleCallback = Callable[[], None]            # no args
LatencyCallback = Callable[[float], None]         # latency in seconds


class RealtimeSession:
    """Async WebSocket client for the OpenAI Realtime API.

    Typical usage::

        session = RealtimeSession(api_key=config.OPENAI_API_KEY)
        session.on_audio = my_audio_handler
        session.on_tool_call = my_tool_handler

        await session.connect()
        await session.update_session(instructions, tools)
        # ... stream audio with send_audio() ...
        await session.run()   # blocks, processing incoming events

    Parameters
    ----------
    api_key : str
        OpenAI API key.
    model : str
        Realtime model identifier.
    """

    def __init__(
        self,
        api_key: str = config.OPENAI_API_KEY,
        model: str = config.REALTIME_MODEL,
        max_retries: int = 10,
        base_delay: float = 2.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._max_retries = max_retries
        self._base_delay = base_delay

        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._connected = False
        self._should_run = False
        self._disconnect_notified = False

        # ── Callbacks (set by the owner) ──────────────────────────────
        self.on_audio: Optional[AudioCallback] = None
        self.on_text: Optional[TextCallback] = None
        self.on_tool_call: Optional[ToolCallCallback] = None
        self.on_connected: Optional[LifecycleCallback] = None
        self.on_disconnected: Optional[LifecycleCallback] = None
        self.on_reconnect_failed: Optional[LifecycleCallback] = None
        self.on_error: Optional[TextCallback] = None

        # User input transcription callback.
        self.on_user_transcript: Optional[TextCallback] = None

        # New callbacks for speaking state, thinking state, and latency.
        self.on_speech_started: Optional[LifecycleCallback] = None
        self.on_speech_ended: Optional[LifecycleCallback] = None
        self.on_input_speech_started: Optional[LifecycleCallback] = None  # barge-in
        self.on_thinking_started: Optional[LifecycleCallback] = None
        self.on_thinking_ended: Optional[LifecycleCallback] = None
        self.on_latency: Optional[LatencyCallback] = None

        # Accumulator for streamed function-call argument deltas keyed
        # by ``response_id:item_id``.
        self._fn_args_buf: Dict[str, str] = {}

        # Track current response audio item so we can map deltas.
        self._current_response_id: Optional[str] = None

        # ── Speaking state tracking ───────────────────────────────────
        self._is_speaking = False
        self._is_thinking = False
        self._response_has_audio = False  # True after first audio delta per response

        # ── Latency tracking ──────────────────────────────────────────
        self._speech_stopped_at: Optional[float] = None  # monotonic timestamp

    # ─────────────────────────────────────────────────── connection lifecycle

    async def connect(self) -> None:
        """Open the WebSocket connection to the Realtime API."""
        if self._connected:
            logger.warning("RealtimeSession already connected")
            return

        url = f"wss://api.openai.com/v1/realtime?model={self._model}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "OpenAI-Beta": "realtime=v1",
        }

        logger.info("Connecting to Realtime API  model=%s", self._model)
        self._ws = await websockets.connect(
            url,
            additional_headers=headers,
            max_size=None,         # allow large messages
            ping_interval=20,      # keep-alive
            ping_timeout=20,
            close_timeout=5,
        )
        self._connected = True
        self._disconnect_notified = False
        logger.info("WebSocket connected")

        if self.on_connected:
            _safe_call(self.on_connected)

    async def disconnect(self) -> None:
        """Gracefully close the WebSocket."""
        self._should_run = False

        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

        self._connected = False
        self._fn_args_buf.clear()
        self._is_speaking = False
        self._response_has_audio = False
        logger.info("WebSocket disconnected")

        if self.on_disconnected and not self._disconnect_notified:
            self._disconnect_notified = True
            _safe_call(self.on_disconnected)

    @property
    def is_connected(self) -> bool:
        return self._connected and self._ws is not None

    # ─────────────────────────────────────────────────── sending events

    async def _send(self, event: Dict[str, Any]) -> None:
        """Serialise and send a JSON event over the WebSocket."""
        if self._ws is None:
            logger.warning("Cannot send -- WebSocket not connected")
            return
        payload = json.dumps(event)
        await self._ws.send(payload)

    async def update_session(
        self,
        instructions: str,
        tools: List[Dict[str, Any]],
    ) -> None:
        """Send a ``session.update`` event to configure the session.

        Parameters
        ----------
        instructions : str
            System instructions (prompt) for the model.
        tools : list[dict]
            Tool/function definitions in OpenAI function-calling format.
        """
        event: Dict[str, Any] = {
            "type": "session.update",
            "session": {
                "modalities": ["text", "audio"],
                "instructions": instructions,
                "voice": config.VOICE_MODEL,
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "input_audio_transcription": {
                    "model": "gpt-4o-mini-transcribe",
                },
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": config.VAD_THRESHOLD,
                    "silence_duration_ms": config.VAD_SILENCE_DURATION_MS,
                },
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 0.7,
            },
        }
        await self._send(event)
        logger.debug("Sent session.update")

    async def send_audio(self, chunk: bytes) -> None:
        """Stream a chunk of PCM16 audio to the input buffer.

        The chunk is base64-encoded before sending as required by the
        Realtime API protocol.
        """
        b64 = base64.b64encode(chunk).decode("ascii")
        await self._send({
            "type": "input_audio_buffer.append",
            "audio": b64,
        })

    async def send_tool_result(self, call_id: str, result: str) -> None:
        """Send the output of a function/tool call back to the model.

        Parameters
        ----------
        call_id : str
            The ``call_id`` from the original tool invocation event.
        result : str
            JSON-serialised result string.
        """
        await self._send({
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": call_id,
                "output": result,
            },
        })
        # After providing tool output, ask the model to continue.
        await self._send({"type": "response.create"})
        logger.debug("Sent tool result for call_id=%s", call_id)

    async def send_text_message(self, text: str) -> None:
        """Inject a system/user text message and trigger a response.

        Useful for proactive triggers (e.g. notifying the AI about a new
        unknown face).
        """
        await self._send({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": text},
                ],
            },
        })
        await self._send({"type": "response.create"})
        logger.debug("Sent text message injection: %s", text[:80])

    # ─────────────────────────────────────────────────── main receive loop

    async def run(self) -> None:
        """Block and process incoming WebSocket messages until disconnected.

        This method handles reconnection with exponential backoff: if the
        WebSocket drops unexpectedly it retries with increasing delays up
        to ``_max_retries`` consecutive failures.
        """
        self._should_run = True
        attempt = 0

        while self._should_run:
            try:
                await self._receive_loop()
                # Successful receive loop means connection was alive; reset counter.
                attempt = 0
            except asyncio.CancelledError:
                logger.debug("Realtime receive loop cancelled during shutdown")
                break
            except websockets.exceptions.ConnectionClosedError as exc:
                logger.warning("WebSocket closed unexpectedly: %s", exc)
            except websockets.exceptions.ConnectionClosedOK:
                logger.info("WebSocket closed normally")
            except Exception:
                logger.exception("Unexpected error in receive loop")

            if not self._should_run:
                break

            # ── Reconnection with exponential backoff ─────────────────
            self._connected = False
            self._is_speaking = False
            self._is_thinking = False
            self._response_has_audio = False
            if self.on_disconnected and not self._disconnect_notified:
                self._disconnect_notified = True
                _safe_call(self.on_disconnected)

            if attempt >= self._max_retries:
                logger.error(
                    "Max reconnection retries (%d) exceeded -- giving up",
                    self._max_retries,
                )
                if self.on_reconnect_failed:
                    _safe_call(self.on_reconnect_failed)
                _safe_call(self.on_disconnected) if self.on_disconnected else None
                return

            delay = min(self._base_delay * (2 ** attempt), 60.0)
            delay *= 0.5 + random.random()  # jitter
            logger.info(
                "Attempting reconnection in %.1f s  (attempt %d/%d) ...",
                delay, attempt + 1, self._max_retries,
            )
            await asyncio.sleep(delay)

            try:
                await self.connect()
                attempt = 0  # reset on successful connection
            except Exception:
                attempt += 1
                logger.exception(
                    "Reconnection attempt %d/%d failed",
                    attempt, self._max_retries,
                )
                continue

    async def _receive_loop(self) -> None:
        """Inner loop: read messages until the socket closes."""
        if self._ws is None:
            return

        async for raw in self._ws:
            if not self._should_run:
                break
            try:
                event = json.loads(raw)
                await self._handle_event(event)
            except asyncio.CancelledError:
                raise
            except json.JSONDecodeError:
                logger.warning("Received non-JSON message (len=%d)", len(raw))
            except Exception:
                logger.exception("Error handling server event")

    # ─────────────────────────────────────────────────── event dispatch

    async def _handle_event(self, event: Dict[str, Any]) -> None:
        """Dispatch a single incoming server event."""
        etype = event.get("type", "")

        if etype == "session.created":
            logger.info("Realtime session created  id=%s", event.get("session", {}).get("id"))

        elif etype == "session.updated":
            logger.debug("Session updated successfully")

        elif etype == "conversation.item.input_audio_transcription.completed":
            transcript = event.get("transcript", "").strip()
            if transcript and self.on_user_transcript:
                _safe_call(self.on_user_transcript, transcript)

        elif etype == "response.audio.delta":
            self._handle_audio_delta(event)

        elif etype == "response.audio_transcript.delta":
            self._handle_text_delta(event)

        elif etype == "response.function_call_arguments.delta":
            self._handle_fn_args_delta(event)

        elif etype == "response.function_call_arguments.done":
            self._handle_fn_args_done(event)

        elif etype == "response.audio.done":
            # Audio stream for this response item is complete.
            if self._is_speaking:
                self._is_speaking = False
                self._response_has_audio = False
                if self.on_speech_ended:
                    _safe_call(self.on_speech_ended)

        elif etype == "response.done":
            # Clear any leftover argument fragments for this response.
            response_id = event.get("response", {}).get("id", "")
            if response_id:
                keys_to_remove = [
                    k for k in self._fn_args_buf if k.startswith(response_id + ":")
                ]
                for k in keys_to_remove:
                    del self._fn_args_buf[k]
            self._current_response_id = None

            # Ensure speaking and thinking states are reset on response.done.
            if self._is_speaking:
                self._is_speaking = False
                self._response_has_audio = False
                if self.on_speech_ended:
                    _safe_call(self.on_speech_ended)
            if self._is_thinking:
                self._is_thinking = False
                if self.on_thinking_ended:
                    _safe_call(self.on_thinking_ended)

        elif etype == "input_audio_buffer.speech_started":
            logger.debug("User speech started (barge-in)")
            # Cancel current AI response so user can interrupt.
            if self._is_speaking or self._response_has_audio:
                try:
                    await self._send({"type": "response.cancel"})
                except Exception:
                    pass  # Harmless if no active response.
            # Notify owner to clear audio playback.
            if self.on_input_speech_started:
                _safe_call(self.on_input_speech_started)
            # Reset speaking state.
            if self._is_speaking:
                self._is_speaking = False
                self._response_has_audio = False
                if self.on_speech_ended:
                    _safe_call(self.on_speech_ended)

        elif etype == "input_audio_buffer.speech_stopped":
            logger.debug("User speech stopped")
            # Record timestamp for latency measurement.
            self._speech_stopped_at = time.monotonic()
            # Thinking state: AI is now processing user input.
            if not self._is_thinking:
                self._is_thinking = True
                if self.on_thinking_started:
                    _safe_call(self.on_thinking_started)

        elif etype == "error":
            msg = event.get("error", {}).get("message", "")
            # Suppress harmless "no active response" from barge-in cancel.
            if "no active response" in msg.lower():
                logger.debug("Barge-in cancel: %s (harmless)", msg)
            else:
                if (
                    "insufficient_quota" in msg.lower()
                    or "exceeded your current quota" in msg.lower()
                ):
                    self._should_run = False
                logger.error("Realtime API error: %s", msg or event)
                if self.on_error:
                    _safe_call(self.on_error, msg or str(event))

        # Other events (rate_limits, etc.) are silently ignored.

    # ── Audio ─────────────────────────────────────────────────────────

    def _handle_audio_delta(self, event: Dict[str, Any]) -> None:
        """Decode base64 audio and forward to the audio callback."""
        b64 = event.get("delta", "")
        if not b64 or self.on_audio is None:
            return

        # ── Speaking state: first audio delta per response ────────────
        if not self._response_has_audio:
            self._response_has_audio = True
            self._is_speaking = True
            if self.on_speech_started:
                _safe_call(self.on_speech_started)

            # End thinking state -- AI has started responding.
            if self._is_thinking:
                self._is_thinking = False
                if self.on_thinking_ended:
                    _safe_call(self.on_thinking_ended)

            # ── Latency measurement ───────────────────────────────────
            if self._speech_stopped_at is not None and self.on_latency:
                latency = time.monotonic() - self._speech_stopped_at
                _safe_call(self.on_latency, latency)
                self._speech_stopped_at = None

        try:
            pcm_bytes = base64.b64decode(b64)
            self.on_audio(pcm_bytes)
        except Exception:
            logger.exception("Error decoding audio delta")

    # ── Text transcript ───────────────────────────────────────────────

    def _handle_text_delta(self, event: Dict[str, Any]) -> None:
        delta = event.get("delta", "")
        if delta and self.on_text:
            _safe_call(self.on_text, delta)

    # ── Function/tool calls ───────────────────────────────────────────

    def _handle_fn_args_delta(self, event: Dict[str, Any]) -> None:
        """Accumulate streamed function-call argument fragments."""
        key = self._fn_call_key(event)
        delta = event.get("delta", "")
        self._fn_args_buf[key] = self._fn_args_buf.get(key, "") + delta
        # Cap buffer size to prevent memory leak from malformed responses.
        if len(self._fn_args_buf) > 50:
            oldest = next(iter(self._fn_args_buf))
            del self._fn_args_buf[oldest]

    def _handle_fn_args_done(self, event: Dict[str, Any]) -> None:
        """A complete function-call has been emitted by the model."""
        key = self._fn_call_key(event)
        full_args = self._fn_args_buf.pop(key, "")

        call_id = event.get("call_id", "")
        tool_name = event.get("name", "")

        logger.info("Tool call: %s(%s)  call_id=%s", tool_name, full_args[:120], call_id)

        if self.on_tool_call:
            _safe_call(self.on_tool_call, call_id, tool_name, full_args)

    @staticmethod
    def _fn_call_key(event: Dict[str, Any]) -> str:
        """Build a unique key for a function-call accumulator entry."""
        return f"{event.get('response_id', '')}:{event.get('item_id', '')}"


# ── Helpers ───────────────────────────────────────────────────────────────

def _safe_call(fn: Callable, *args: Any) -> None:
    """Call *fn* and swallow exceptions so one bad callback never breaks
    the receive loop."""
    try:
        fn(*args)
    except Exception:
        logger.exception("Error in callback %s", fn)
