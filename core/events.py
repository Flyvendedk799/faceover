"""Thread-safe event bus for inter-subsystem communication."""

import logging
import threading
from collections import defaultdict
from typing import Any, Callable

logger = logging.getLogger(__name__)


class EventBus:
    """Simple pub/sub event bus with token-based unsubscription. Thread-safe via locks."""

    def __init__(self):
        self._subscribers: dict[str, dict[int, Callable]] = defaultdict(dict)
        self._lock = threading.Lock()
        self._next_token: int = 0

    def subscribe(self, event_type: str, callback: Callable) -> int:
        """Register a callback for an event type.

        Returns
        -------
        int
            A unique token that can be passed to :meth:`unsubscribe` to
            remove this specific subscription.
        """
        with self._lock:
            token = self._next_token
            self._next_token += 1
            self._subscribers[event_type][token] = callback
            return token

    def unsubscribe(self, token: int, event_type: str | None = None) -> None:
        """Remove a subscription by token.

        Parameters
        ----------
        token : int
            The token returned by :meth:`subscribe`.
        event_type : str, optional
            If provided, only search within that event type for faster
            removal.  If omitted, searches across all event types.
        """
        with self._lock:
            if event_type is not None:
                self._subscribers[event_type].pop(token, None)
            else:
                for subs in self._subscribers.values():
                    if token in subs:
                        del subs[token]
                        break

    def publish(self, event_type: str, data: Any = None) -> None:
        """Publish an event, calling all subscribers in the caller's thread."""
        with self._lock:
            callbacks = list(self._subscribers[event_type].values())

        for cb in callbacks:
            try:
                cb(data)
            except Exception:
                logger.exception("Error in %s handler %r", event_type, cb)


# ── Event type constants ──────────────────────────────────────────

# Camera events
FRAME_CAPTURED = "frame_captured"

# Face pipeline events
FACES_UPDATED = "faces_updated"          # List[TrackedFace]
FACE_NEW_UNKNOWN = "face_new_unknown"    # TrackedFace (unknown for > threshold)
FACE_IDENTIFIED = "face_identified"      # TrackedFace (just matched to DB)
FACE_LOST = "face_lost"                  # TrackedFace (left the frame)

# Voice events
VOICE_CONNECTED = "voice_connected"
VOICE_DISCONNECTED = "voice_disconnected"
AI_RESPONSE_TEXT = "ai_response_text"    # str (for GUI captions)
AI_USER_TRANSCRIPT = "ai_user_transcript"  # str (user speech transcription)
AI_TOOL_CALLED = "ai_tool_called"        # dict (tool name + args)
AI_TOOL_RESULT = "ai_tool_result"        # dict (tool name + result summary)

# Database events
PERSON_SAVED = "person_saved"            # PersonRecord
PERSON_UPDATED = "person_updated"        # PersonRecord

# Scene events
SCENE_UPDATED = "scene_updated"          # SceneState

# Vision events
OBJECTS_UPDATED = "objects_updated"      # list[ObjectDetection]
OBJECT_FOCUSED = "object_focused"        # ObjectDetection
OBJECT_ACTIVITY = "object_activity"      # ObjectActivity
MOTION_DETECTED = "motion_detected"      # MotionEvent
SCENE_DESCRIBED = "scene_described"      # SceneDescription

# Memory events
MEMORY_SAVED = "memory_saved"            # MemoryRecord
SESSION_STARTED = "session_started"      # SessionRecord
SESSION_ENDED = "session_ended"          # SessionRecord

# Voice enhancement events
VOICE_SPEAKING = "voice_speaking"        # bool (True=started, False=stopped)
VOICE_THINKING = "voice_thinking"        # bool (True=processing, False=done)
VOICE_LATENCY = "voice_latency"          # float (seconds)
VOICE_BARGE_IN = "voice_barge_in"        # None

# AI UI control events
AI_HIGHLIGHT = "ai_highlight"            # dict (label, region, color)
AI_NOTIFICATION = "ai_notification"      # dict (text, color)
AI_LABEL_OVERRIDE = "ai_label_override"  # dict (yolo_label, custom_label)

# Audio level events (for HUD waveform)
MIC_LEVEL = "mic_level"                  # tuple[float, float] (rms, peak)
AI_LEVEL = "ai_level"                    # tuple[float, float] (rms, peak)
