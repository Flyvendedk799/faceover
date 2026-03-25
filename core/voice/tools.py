"""Tool definitions and executor for the OpenAI Realtime API.

Each tool exposes a face-related capability that the AI assistant can invoke
during a conversation.  The ``ToolExecutor`` bridges tool calls coming from
the Realtime API to the local ``FaceRepository`` and live scene state.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import re
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional

import numpy as np

import config
from core.db.repository import FaceRepository
from core.types import SceneState, TrackedFace

logger = logging.getLogger(__name__)

# ── Tool JSON schemas (OpenAI function-calling format) ────────────────────

TOOL_GET_VISIBLE_FACES = {
    "type": "function",
    "name": "get_visible_faces",
    "description": (
        "Returns a text description of all faces currently visible in the "
        "camera. Use this to understand who is in view right now."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
    },
}

TOOL_SAVE_NEW_PERSON = {
    "type": "function",
    "name": "save_new_person",
    "description": (
        "Save a currently visible unknown face as a new person in the "
        "database.  Requires the face_track_id of the face to save and "
        "the person's name.  Optionally include notes about them."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "face_track_id": {
                "type": "string",
                "description": "The track ID of the face currently visible (from get_visible_faces).",
            },
            "name": {
                "type": "string",
                "description": "The name to assign to this person.",
            },
            "notes": {
                "type": "string",
                "description": "Optional notes about this person.",
            },
        },
        "required": ["face_track_id", "name"],
    },
}

TOOL_LOOKUP_PERSON = {
    "type": "function",
    "name": "lookup_person",
    "description": (
        "Look up a person in the database by name (fuzzy match). "
        "Returns their stored information if found."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The name to search for (partial matches work).",
            },
        },
        "required": ["name"],
    },
}

TOOL_ASSOCIATE_NAME_WITH_FACE = {
    "type": "function",
    "name": "associate_name_with_face",
    "description": (
        "Associate an already-known person name with a currently visible "
        "face.  Use when you hear a name mentioned and can match it to "
        "someone visible in the camera."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The name of the person (must already exist in the database).",
            },
            "face_track_id": {
                "type": "string",
                "description": "The track ID of the visible face to associate.",
            },
        },
        "required": ["name", "face_track_id"],
    },
}

TOOL_GET_PERSON_HISTORY = {
    "type": "function",
    "name": "get_person_history",
    "description": (
        "Get detailed history and statistics for a known person, including "
        "sighting count, total time seen, and when they were first/last seen."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The name of the person to look up.",
            },
        },
        "required": ["name"],
    },
}

# ── New tool definitions ──────────────────────────────────────────────────

TOOL_REMEMBER = {
    "type": "function",
    "name": "remember",
    "description": (
        "Save a piece of information to persistent memory. Use this to "
        "remember facts, preferences, or observations about people or "
        "the environment. Memories persist across sessions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "content": {
                "type": "string",
                "description": "The information to remember.",
            },
            "importance": {
                "type": "number",
                "description": "Importance score from 0.0 (trivial) to 1.0 (critical). Default 0.5.",
            },
            "person_name": {
                "type": "string",
                "description": "Optional name of the person this memory is about.",
            },
        },
        "required": ["content"],
    },
}

TOOL_RECALL = {
    "type": "function",
    "name": "recall",
    "description": (
        "Search persistent memory for relevant information. Returns "
        "memories ranked by semantic relevance to the query."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to search for in memory.",
            },
            "person_name": {
                "type": "string",
                "description": "Optional: limit search to memories about this person.",
            },
        },
        "required": ["query"],
    },
}

TOOL_GET_SESSION_HISTORY = {
    "type": "function",
    "name": "get_session_history",
    "description": (
        "Get summaries of recent conversation sessions. Useful for "
        "understanding what was discussed previously."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "Maximum number of sessions to return. Default 5.",
            },
        },
        "required": [],
    },
}

TOOL_DESCRIBE_SCENE = {
    "type": "function",
    "name": "describe_scene",
    "description": (
        "Use GPT-4o Vision to analyze the current camera frame in detail. "
        "Can answer specific questions about what is visible. More detailed "
        "than the automatic object detection."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "Optional specific question about the scene (e.g. 'What color is the shirt?').",
            },
        },
        "required": [],
    },
}

TOOL_GET_OBJECTS = {
    "type": "function",
    "name": "get_objects",
    "description": (
        "Returns a list of all objects currently detected by the local "
        "YOLO model (excludes people, which are tracked separately as faces)."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
    },
}

TOOL_ANALYZE_IMAGE = {
    "type": "function",
    "name": "analyze_image",
    "description": (
        "Send the current camera frame to GPT-4o Vision with a specific "
        "question. Use for detailed visual analysis like reading text, "
        "identifying brands, describing colors, etc."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question to answer about the current camera view.",
            },
        },
        "required": ["question"],
    },
}

TOOL_IDENTIFY_OBJECT = {
    "type": "function",
    "name": "identify_object",
    "description": (
        "Identify or summarize the currently focused object, or a specific tracked object, "
        "using the current scene state. Use this before saving or renaming an object."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "track_id": {
                "type": "string",
                "description": "Optional tracked object id to inspect directly.",
            },
            "label": {
                "type": "string",
                "description": "Optional label hint for object lookup.",
            },
            "region": {
                "type": "string",
                "description": "Optional region hint such as left, center, or right.",
            },
        },
        "required": [],
    },
}

TOOL_HIGHLIGHT_OBJECT = {
    "type": "function",
    "name": "highlight_object",
    "description": (
        "Draw a labeled highlight box on the camera HUD to visually mark "
        "an object or region. Use this to point out objects, draw attention "
        "to something, or show the user what you're referring to. The "
        "highlight appears for a few seconds then fades. You can specify "
        "where to draw the box and what label to show."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "label": {
                "type": "string",
                "description": "Short label for the highlight (e.g. 'Pepsi Can', 'Your Phone').",
            },
            "track_id": {
                "type": "string",
                "description": "Optional tracked object id to highlight directly.",
            },
            "region": {
                "type": "string",
                "description": (
                    "Where on screen to draw the highlight. Use one of: "
                    "'center', 'left', 'right', 'top', 'bottom', "
                    "'top-left', 'top-right', 'bottom-left', 'bottom-right'. "
                    "Or specify 'hand' to highlight near the person's hand area."
                ),
            },
            "color": {
                "type": "string",
                "description": "Color of the highlight: 'cyan' (default), 'green', 'amber', 'blue'.",
            },
        },
        "required": ["label"],
    },
}

TOOL_SHOW_NOTIFICATION = {
    "type": "function",
    "name": "show_notification",
    "description": (
        "Show a text notification on the HUD overlay. Use this to display "
        "information, confirmations, or status updates visually to the user. "
        "The notification slides in and fades after a few seconds."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The notification text to display.",
            },
            "color": {
                "type": "string",
                "description": "Color: 'cyan' (default), 'green', 'amber', 'blue', 'red'.",
            },
        },
        "required": ["text"],
    },
}

TOOL_SAVE_OBJECT = {
    "type": "function",
    "name": "save_object",
    "description": (
        "Remember a specific object the user showed you. Associates a "
        "YOLO detection class (e.g. 'bottle') with the real object name "
        "(e.g. 'Pepsi Can'). The system will remember this across sessions "
        "and the tracking label will update automatically."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "yolo_label": {
                "type": "string",
                "description": "Optional generic YOLO class (e.g. 'bottle', 'cup', 'cell phone').",
            },
            "custom_name": {
                "type": "string",
                "description": "The specific name to remember (e.g. 'Pepsi Can', 'My iPhone').",
            },
            "notes": {
                "type": "string",
                "description": "Optional notes about the object.",
            },
            "track_id": {
                "type": "string",
                "description": "Optional live tracked object id to bind immediately.",
            },
            "persistence": {
                "type": "string",
                "description": "Rename durability: 'track_only' or 'persistent_alias'.",
            },
        },
        "required": ["custom_name"],
    },
}

TOOL_RECALL_OBJECT = {
    "type": "function",
    "name": "recall_object",
    "description": (
        "Search for a previously saved object by name. Returns stored "
        "information about the object if found."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The name to search for (partial matches work).",
            },
        },
        "required": ["name"],
    },
}

TOOL_GET_SPATIAL_LAYOUT = {
    "type": "function",
    "name": "get_spatial_layout",
    "description": (
        "Returns a structured spatial map of everything visible: faces and "
        "objects with their screen positions (left/center/right, top/middle/bottom). "
        "Use this to answer 'What's to my left?' or 'Where is the laptop?'."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
    },
}

TOOL_GET_RELATIONSHIPS = {
    "type": "function",
    "name": "get_relationships",
    "description": (
        "Get the people a person is most often seen with. Returns a list "
        "of names and how many times they've been seen together."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The person's name to look up relationships for.",
            },
        },
        "required": ["name"],
    },
}

ALL_TOOLS: List[Dict[str, Any]] = [
    TOOL_GET_VISIBLE_FACES,
    TOOL_SAVE_NEW_PERSON,
    TOOL_LOOKUP_PERSON,
    TOOL_ASSOCIATE_NAME_WITH_FACE,
    TOOL_GET_PERSON_HISTORY,
    TOOL_REMEMBER,
    TOOL_RECALL,
    TOOL_GET_SESSION_HISTORY,
    TOOL_DESCRIBE_SCENE,
    TOOL_GET_OBJECTS,
    TOOL_ANALYZE_IMAGE,
    TOOL_IDENTIFY_OBJECT,
    TOOL_HIGHLIGHT_OBJECT,
    TOOL_SHOW_NOTIFICATION,
    TOOL_SAVE_OBJECT,
    TOOL_RECALL_OBJECT,
    {
        "type": "function",
        "name": "forget_person",
        "description": (
            "Delete all data about a person from the database: their face "
            "embeddings, memories, facts, and sighting history. Use when "
            "the user asks to forget someone or delete their data."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The name of the person to forget.",
                },
            },
            "required": ["name"],
        },
    },
    TOOL_GET_RELATIONSHIPS,
    TOOL_GET_SPATIAL_LAYOUT,
    {
        "type": "function",
        "name": "take_screenshot",
        "description": (
            "Capture and save the current camera frame with HUD overlays as "
            "a screenshot. Saved to the data/ folder. Use when the user asks "
            "to take a picture or save what's on screen."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Optional filename (without extension). Defaults to timestamp.",
                },
            },
            "required": [],
        },
    },
]


# ── Tool executor ─────────────────────────────────────────────────────────

class ToolExecutor:
    """Executes tool calls from the Realtime API against local state.

    Parameters
    ----------
    repository : FaceRepository
        Database access layer.
    get_scene : callable
        Zero-arg callable returning the current ``SceneState``.
    on_person_saved : callable, optional
        Invoked with ``(track_id, person_id, name)`` after a new person is
        saved so the caller can update face tracking state.
    memory_manager : optional
        MemoryManager instance for remember/recall tools.
    scene_analyzer : optional
        SceneAnalyzer instance for vision tools.
    api_executor : optional
        ApiExecutor instance for custom API tools.
    get_frame : callable, optional
        Zero-arg callable returning the current camera frame (np.ndarray)
        for vision tools.
    """

    def __init__(
        self,
        repository: FaceRepository,
        get_scene: Callable[[], SceneState],
        on_person_saved: Optional[Callable[[str, int, str], None]] = None,
        memory_manager: Optional[Any] = None,
        scene_analyzer: Optional[Any] = None,
        api_executor: Optional[Any] = None,
        get_frame: Optional[Callable[[], Optional[np.ndarray]]] = None,
        on_highlight: Optional[Callable] = None,
        on_notification: Optional[Callable] = None,
        clip_recognizer: Optional[Any] = None,
    ) -> None:
        self._repo = repository
        self._get_scene = get_scene
        self._on_person_saved = on_person_saved
        self._memory_manager = memory_manager
        self._scene_analyzer = scene_analyzer
        self._api_executor = api_executor
        self._get_frame = get_frame
        self._on_highlight = on_highlight
        self._on_notification = on_notification
        self._on_label_override: Optional[Callable] = None
        self._clip_recognizer = clip_recognizer

        self._call_times: deque[float] = deque(maxlen=30)
        self._max_calls_per_second: float = 10.0
        self._recent_calls: dict[str, float] = {}

        self._handlers: Dict[str, Callable[..., str]] = {
            "get_visible_faces": self._handle_get_visible_faces,
            "save_new_person": self._handle_save_new_person,
            "lookup_person": self._handle_lookup_person,
            "associate_name_with_face": self._handle_associate_name,
            "get_person_history": self._handle_get_person_history,
            "remember": self._handle_remember,
            "recall": self._handle_recall,
            "get_session_history": self._handle_get_session_history,
            "describe_scene": self._handle_describe_scene,
            "get_objects": self._handle_get_objects,
            "analyze_image": self._handle_analyze_image,
            "identify_object": self._handle_identify_object,
            "highlight_object": self._handle_highlight_object,
            "show_notification": self._handle_show_notification,
            "save_object": self._handle_save_object,
            "recall_object": self._handle_recall_object,
            "forget_person": self._handle_forget_person,
            "get_relationships": self._handle_get_relationships,
            "get_spatial_layout": self._handle_get_spatial_layout,
            "take_screenshot": self._handle_take_screenshot,
        }

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Run a tool and return the JSON-serialised result string.

        Parameters
        ----------
        tool_name : str
            Must match one of the registered handler names.
        arguments : dict
            Parsed JSON arguments from the Realtime API.

        Returns
        -------
        str
            A JSON string to send back as the function_call_output.
        """
        # ── Rate limiting ─────────────────────────────────────────────
        now = time.monotonic()
        # Count calls within the last 1 second
        while self._call_times and (now - self._call_times[0]) > 1.0:
            self._call_times.popleft()
        if len(self._call_times) >= self._max_calls_per_second:
            logger.warning(
                "Tool rate limit exceeded (%.0f calls/s) -- rejecting %s",
                self._max_calls_per_second,
                tool_name,
            )
            return json.dumps({"error": "Rate limit exceeded. Please wait a moment."})
        self._call_times.append(now)

        # ── Dispatch ──────────────────────────────────────────────────
        handler = self._handlers.get(tool_name)
        if handler is not None:
            try:
                return handler(**arguments)
            except Exception as exc:
                logger.exception("Tool %s raised an error", tool_name)
                return json.dumps({"error": str(exc)})

        # ── Check API executor for custom API tools ───────────────────
        if self._api_executor is not None and self._api_executor.can_handle(tool_name):
            try:
                return self._api_executor.execute(tool_name, arguments)
            except Exception as exc:
                logger.exception("API tool %s raised an error", tool_name)
                return json.dumps({"error": str(exc)})

        logger.warning("Unknown tool requested: %s", tool_name)
        return json.dumps({"error": f"Unknown tool: {tool_name}"})

    async def execute_async(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        *,
        executor: concurrent.futures.Executor,
    ) -> str:
        """Async execution entrypoint used by the voice loop."""
        if self._is_debounced(tool_name, arguments):
            return json.dumps({"success": True, "message": "Skipped duplicate tool call."})

        if tool_name == "describe_scene":
            return await self._describe_scene_async_impl(**arguments)
        if tool_name == "analyze_image":
            return await self._analyze_image_async_impl(**arguments)

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(executor, self.execute, tool_name, arguments)

    def _is_debounced(self, tool_name: str, arguments: Dict[str, Any]) -> bool:
        fingerprint = f"{tool_name}:{json.dumps(arguments, sort_keys=True, default=str)}"
        now = time.monotonic()
        self._recent_calls = {
            key: ts
            for key, ts in self._recent_calls.items()
            if now - ts <= config.TOOL_DEBOUNCE_WINDOW_S
        }
        if fingerprint in self._recent_calls:
            logger.debug("Debounced duplicate tool call: %s", fingerprint)
            return True
        self._recent_calls[fingerprint] = now
        return False

    # ─────────────────────────────────────────────── individual handlers

    def _handle_get_visible_faces(self) -> str:
        scene = self._get_scene()
        return json.dumps({"scene": scene.describe()})

    def _handle_save_new_person(
        self, face_track_id: str, name: str, notes: str = ""
    ) -> str:
        scene = self._get_scene()
        face = self._find_face(scene, face_track_id)
        if face is None:
            return json.dumps({
                "error": f"No visible face with track_id '{face_track_id}'. "
                         f"Current faces: {[f.track_id for f in scene.faces]}"
            })

        if face.embedding is None:
            return json.dumps({
                "error": "Face embedding not yet computed. Please wait a moment and try again."
            })

        person_id = self._repo.save_person(
            name=name,
            embedding=face.embedding,
            notes=notes,
            quality=face.confidence,
        )

        if self._on_person_saved:
            try:
                self._on_person_saved(face_track_id, person_id, name)
            except Exception:
                logger.exception("on_person_saved callback failed")

        logger.info("Saved person '%s' (id=%d) from face %s", name, person_id, face_track_id)
        return json.dumps({
            "success": True,
            "person_id": person_id,
            "name": name,
            "message": f"Saved {name} successfully.",
        })

    def _handle_lookup_person(self, name: str) -> str:
        person = self._repo.lookup_by_name(name)
        if person is None:
            return json.dumps({"found": False, "message": f"No person named '{name}' found."})

        return json.dumps({
            "found": True,
            "person_id": person.id,
            "name": person.name,
            "notes": person.notes,
            "times_seen": person.times_seen,
            "first_seen": person.first_seen.isoformat() if person.first_seen else None,
            "last_seen": person.last_seen.isoformat() if person.last_seen else None,
        })

    def _handle_associate_name(self, name: str, face_track_id: str) -> str:
        person = self._repo.lookup_by_name(name)
        if person is None:
            return json.dumps({
                "error": f"No person named '{name}' in the database. "
                         f"Use save_new_person to create them first."
            })

        scene = self._get_scene()
        face = self._find_face(scene, face_track_id)
        if face is None:
            return json.dumps({
                "error": f"No visible face with track_id '{face_track_id}'."
            })

        # Store an additional embedding for the person if available.
        if face.embedding is not None:
            self._repo.add_embedding(
                person.id, face.embedding, quality=face.confidence, source="voice_association"
            )

        self._repo.update_last_seen(person.id)

        if self._on_person_saved:
            try:
                self._on_person_saved(face_track_id, person.id, person.name)
            except Exception:
                logger.exception("on_person_saved callback failed")

        logger.info("Associated face %s with person '%s' (id=%d)", face_track_id, person.name, person.id)
        return json.dumps({
            "success": True,
            "person_id": person.id,
            "name": person.name,
            "message": f"Associated the visible face with {person.name}.",
        })

    def _handle_get_person_history(self, name: str) -> str:
        person = self._repo.lookup_by_name(name)
        if person is None:
            return json.dumps({"error": f"No person named '{name}' found."})

        stats = self._repo.get_person_stats(person.id)
        return json.dumps(stats)

    # ── Memory tools ──────────────────────────────────────────────────

    def _handle_remember(
        self, content: str, importance: float = 0.5, person_name: str = ""
    ) -> str:
        if self._memory_manager is None:
            return json.dumps({"error": "Memory system not available."})

        person_id = None
        if person_name:
            person = self._repo.lookup_by_name(person_name)
            if person is not None:
                person_id = person.id

        try:
            mem_id = self._memory_manager.save_memory(
                content=content,
                memory_type="observation",
                importance=max(0.0, min(1.0, importance)),
                person_id=person_id,
            )
            return json.dumps({
                "success": True,
                "memory_id": mem_id,
                "message": f"Remembered: {content[:80]}",
            })
        except Exception as exc:
            logger.exception("remember tool failed")
            return json.dumps({"error": f"Failed to save memory: {exc}"})

    def _handle_recall(self, query: str, person_name: str = "") -> str:
        if self._memory_manager is None:
            return json.dumps({"error": "Memory system not available."})

        person_id = None
        if person_name:
            person = self._repo.lookup_by_name(person_name)
            if person is not None:
                person_id = person.id

        try:
            memories = self._memory_manager.recall(query=query, person_id=person_id)
            if not memories:
                return json.dumps({"results": [], "message": "No relevant memories found."})

            results = []
            for mem in memories:
                results.append({
                    "content": mem.content,
                    "importance": round(mem.importance, 2),
                    "type": mem.memory_type,
                })
            return json.dumps({"results": results, "count": len(results)})
        except Exception as exc:
            logger.exception("recall tool failed")
            return json.dumps({"error": f"Failed to search memory: {exc}"})

    def _handle_get_session_history(self, limit: int = 5) -> str:
        try:
            sessions = self._repo.get_recent_sessions(limit=limit)
            if not sessions:
                return json.dumps({"sessions": [], "message": "No previous sessions found."})

            results = []
            for sess in sessions:
                results.append({
                    "id": sess.id,
                    "start_time": sess.start_time.isoformat() if sess.start_time else None,
                    "end_time": sess.end_time.isoformat() if sess.end_time else None,
                    "summary": sess.summary or "(no summary)",
                })
            return json.dumps({"sessions": results, "count": len(results)})
        except Exception as exc:
            logger.exception("get_session_history tool failed")
            return json.dumps({"error": f"Failed to get session history: {exc}"})

    # ── Vision tools ──────────────────────────────────────────────────

    def _handle_describe_scene(self, question: str = "") -> str:
        if self._scene_analyzer is None:
            return json.dumps({"error": "Scene analyzer not available."})
        if self._get_frame is None:
            return json.dumps({"error": "Camera frame not available."})

        frame = self._get_frame()
        if frame is None:
            return json.dumps({"error": "No camera frame available right now."})

        try:
            # SceneAnalyzer.analyze is async, so we need to run it from
            # synchronous context.  Use asyncio to schedule on the running loop.
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                # Run the async call in a new thread with its own event loop.
                future: concurrent.futures.Future[str] = concurrent.futures.Future()

                async def _run() -> str:
                    return await self._scene_analyzer.analyze(frame, question)

                def _thread_target() -> None:
                    try:
                        new_loop = asyncio.new_event_loop()
                        result = new_loop.run_until_complete(_run())
                        future.set_result(result)
                    except Exception as e:
                        future.set_exception(e)
                    finally:
                        new_loop.close()

                import threading
                t = threading.Thread(target=_thread_target, daemon=True)
                t.start()
                t.join(timeout=8.0)
                description = future.result(timeout=0.1)
            else:
                description = loop.run_until_complete(
                    self._scene_analyzer.analyze(frame, question)
                )
            # Override YOLO labels with the identified name — but only if
            # the description is actually identifying an object (not a
            # yes/no answer or general scene description).
            if self._on_label_override is not None and description:
                dl = description.lower().strip()
                # Skip refusals, yes/no answers, and generic descriptions.
                skip_prefixes = (
                    "yes", "no", "i can", "i don't", "i cannot",
                    "sorry", "i'm sorry", "there is no", "i see a person",
                    "the image shows", "i'm not able",
                )
                if not dl.startswith(skip_prefixes) and "can't identify" not in dl:
                    self._apply_label_override(description)
            return json.dumps({"description": description})
        except Exception as exc:
            logger.exception("describe_scene tool failed")
            return json.dumps({"error": f"Scene analysis failed: {exc}"})

    def _handle_get_objects(self) -> str:
        scene = self._get_scene()
        if not scene.objects:
            return json.dumps({"objects": [], "message": "No objects detected."})

        results = []
        for obj in scene.objects:
            results.append({
                "label": obj.label,
                "display_label": obj.display_label or obj.label,
                "source_label": obj.source_label or obj.label,
                "confidence": round(obj.confidence, 2),
                "track_id": obj.track_id,
                "identity_status": obj.identity_status,
                "focus_score": round(obj.focus_score, 2),
                "persistence_scope": obj.persistence_scope,
                "is_focus": obj.is_focus,
                "position": {
                    "x1": obj.bbox.x1,
                    "y1": obj.bbox.y1,
                    "x2": obj.bbox.x2,
                    "y2": obj.bbox.y2,
                },
            })
        return json.dumps({"objects": results, "count": len(results)})

    def _handle_identify_object(
        self,
        track_id: str = "",
        label: str = "",
        region: str = "",
    ) -> str:
        obj = self._resolve_object_reference(track_id=track_id, label=label, region=region)
        if obj is None:
            return json.dumps({"error": "No matching object found."})
        return json.dumps({
            "track_id": obj.track_id,
            "label": obj.label,
            "display_label": obj.display_label or obj.label,
            "source_label": obj.source_label or obj.label,
            "identity_status": obj.identity_status,
            "focus_score": round(obj.focus_score, 2),
            "persistence_scope": obj.persistence_scope,
            "is_focus": obj.is_focus,
            "position": {
                "x1": obj.bbox.x1,
                "y1": obj.bbox.y1,
                "x2": obj.bbox.x2,
                "y2": obj.bbox.y2,
            },
        })

    def _handle_analyze_image(self, question: str) -> str:
        if self._scene_analyzer is None:
            return json.dumps({"error": "Scene analyzer not available."})
        if self._get_frame is None:
            return json.dumps({"error": "Camera frame not available."})

        frame = self._get_frame()
        if frame is None:
            return json.dumps({"error": "No camera frame available right now."})

        try:
            # Same async-to-sync bridge as describe_scene.
            import concurrent.futures
            import threading as _threading

            future: concurrent.futures.Future[str] = concurrent.futures.Future()

            async def _run() -> str:
                return await self._scene_analyzer.analyze(frame, question)

            def _thread_target() -> None:
                try:
                    new_loop = asyncio.new_event_loop()
                    result = new_loop.run_until_complete(_run())
                    future.set_result(result)
                except Exception as e:
                    future.set_exception(e)
                finally:
                    new_loop.close()

            t = _threading.Thread(target=_thread_target, daemon=True)
            t.start()
            t.join(timeout=8.0)
            analysis = future.result(timeout=0.1)
            return json.dumps({"analysis": analysis})
        except Exception as exc:
            logger.exception("analyze_image tool failed")
            return json.dumps({"error": f"Image analysis failed: {exc}"})

    async def _describe_scene_async_impl(self, question: str = "") -> str:
        if self._scene_analyzer is None:
            return json.dumps({"error": "Scene analyzer not available."})
        if self._get_frame is None:
            return json.dumps({"error": "Camera frame not available."})

        frame = self._get_frame()
        if frame is None:
            return json.dumps({"error": "No camera frame available right now."})

        try:
            description = await self._scene_analyzer.analyze(frame, question)
            return json.dumps({"description": description})
        except Exception as exc:
            logger.exception("describe_scene async tool failed")
            return json.dumps({"error": f"Scene analysis failed: {exc}"})

    async def _analyze_image_async_impl(self, question: str) -> str:
        if self._scene_analyzer is None:
            return json.dumps({"error": "Scene analyzer not available."})
        if self._get_frame is None:
            return json.dumps({"error": "Camera frame not available."})

        frame = self._get_frame()
        if frame is None:
            return json.dumps({"error": "No camera frame available right now."})

        try:
            analysis = await self._scene_analyzer.analyze(frame, question)
            return json.dumps({"analysis": analysis})
        except Exception as exc:
            logger.exception("analyze_image async tool failed")
            return json.dumps({"error": f"Image analysis failed: {exc}"})

    # ── Object memory tools ─────────────────────────────────────────────

    # YOLO classes that often get confused with each other.
    # Only truly confusable YOLO classes (cans get mis-classified between these).
    _YOLO_SIMILAR_CLASSES = {
        "bottle": ["cup"],
        "cup": ["bottle"],
        "cell phone": ["remote"],
        "remote": ["cell phone"],
    }

    def _handle_save_object(
        self,
        yolo_label: str = "",
        custom_name: str = "",
        notes: str = "",
        track_id: str = "",
        persistence: str = "persistent_alias",
    ) -> str:
        validated_name = self._validate_object_name(custom_name)
        if validated_name is None:
            return json.dumps({"error": "That object name is too ambiguous to save safely."})
        try:
            if persistence == "track_only" and not track_id:
                return json.dumps({"error": "track_id is required for track_only saves."})

            obj_id = None
            if persistence != "track_only":
                obj_id = self._repo.save_known_object(yolo_label, validated_name, notes)
            # Record as a correction for the Vision Agent's learning.
            try:
                if persistence != "track_only":
                    self._repo.save_correction(yolo_label, validated_name, context="save_object")
            except Exception:
                pass
            # Set the label override for ALL similar classes immediately.
            if self._on_label_override is not None:
                try:
                    if track_id:
                        self._on_label_override(yolo_label, validated_name, track_id)
                    else:
                        self._on_label_override(yolo_label, validated_name)
                except Exception:
                    pass
            logger.info("Saved object: '%s' → '%s' (id=%d) + %d similar classes",
                        yolo_label, validated_name, obj_id, 0)
            return json.dumps({
                "success": True,
                "object_id": obj_id,
                "message": f"Saved '{validated_name}'.",
            })
        except Exception as exc:
            logger.exception("save_object failed")
            return json.dumps({"error": f"Failed to save object: {exc}"})

    def _handle_recall_object(self, name: str) -> str:
        try:
            obj = self._repo.lookup_object(name)
            if obj is None:
                return json.dumps({"found": False, "message": f"No object named '{name}' found."})
            return json.dumps({
                "found": True,
                "yolo_label": obj.get("yolo_label"),
                "custom_name": obj.get("custom_name"),
                "notes": obj.get("notes", ""),
                "times_seen": obj.get("times_seen", 0),
            })
        except Exception as exc:
            logger.exception("recall_object failed")
            return json.dumps({"error": f"Failed to search objects: {exc}"})

    def _handle_forget_person(self, name: str) -> str:
        person = self._repo.lookup_by_name(name)
        if person is None:
            return json.dumps({"error": f"No person named '{name}' found."})
        try:
            self._repo.delete_person(person.id)
            logger.info("Deleted all data for person '%s' (id=%d)", name, person.id)
            if self._on_notification:
                self._on_notification(f"Forgot {name}", "amber")
            return json.dumps({
                "success": True,
                "message": f"All data for {name} has been deleted.",
            })
        except Exception as exc:
            return json.dumps({"error": f"Failed to delete: {exc}"})

    def _handle_take_screenshot(self, filename: str = "") -> str:
        if self._get_frame is None:
            return json.dumps({"error": "Camera not available."})
        frame = self._get_frame()
        if frame is None:
            return json.dumps({"error": "No frame available."})
        import cv2
        from pathlib import Path
        from config import DATA_DIR
        if not filename:
            from datetime import datetime
            filename = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        path = DATA_DIR / f"{filename}.jpg"
        try:
            cv2.imwrite(str(path), frame)
            logger.info("Screenshot saved: %s", path)
            if self._on_notification:
                self._on_notification(f"Screenshot saved", "green")
            return json.dumps({"success": True, "path": str(path)})
        except Exception as exc:
            return json.dumps({"error": f"Failed to save screenshot: {exc}"})

    def _handle_get_spatial_layout(self) -> str:
        scene = self._get_scene()
        layout = {"faces": [], "objects": []}
        for f in scene.faces:
            zone = scene._zone(f.bbox)
            entry = {"track_id": f.track_id, "zone": zone}
            if f.is_known:
                entry["name"] = f.person_name
            else:
                entry["name"] = "unknown"
            if f.age > 0:
                entry["age"] = f.age
            if f.gender:
                entry["gender"] = f.gender
            layout["faces"].append(entry)
        for obj in scene.objects:
            zone = scene._zone(obj.bbox)
            layout["objects"].append({"label": obj.label, "zone": zone})
        return json.dumps(layout)

    def _handle_get_relationships(self, name: str) -> str:
        person = self._repo.lookup_by_name(name)
        if person is None:
            return json.dumps({"error": f"No person named '{name}' found."})
        rels = self._repo.get_relationships(person.id)
        if not rels:
            return json.dumps({"relationships": [], "message": f"{name} hasn't been seen with anyone."})
        results = []
        for r in rels:
            results.append({
                "partner": r.get("partner_name", "unknown"),
                "times_together": r.get("times_seen_together", 0),
            })
        return json.dumps({"relationships": results, "count": len(results)})

    # ── UI control tools ────────────────────────────────────────────────

    # YOLO class labels that can be overridden with specific names.
    _YOLO_GENERIC_LABELS = {
        "bottle", "cup", "wine glass", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
        "donut", "cake", "cell phone", "laptop", "mouse", "remote",
        "keyboard", "book", "clock", "vase", "scissors", "teddy bear",
        "hair drier", "toothbrush", "handbag", "backpack", "umbrella",
        "sports ball", "knife", "spoon", "fork",
    }

    def _apply_label_override(self, description: str) -> None:
        """Parse a GPT-4o description and set label overrides for matching YOLO classes."""
        import re

        desc_lower = description.lower().strip().rstrip(".")

        # Extract the object name using multiple regex patterns.
        obj_name = None
        patterns = [
            # "holding a can of Pepsi" → "can of Pepsi"
            r'holding\s+(?:a\s+|an\s+)(.+?)(?:\s+in\b|\s+on\b|\s+with\b|\s+near\b|\.|,|$)',
            # "is a can of Pepsi" → "can of Pepsi"
            r'(?:is|it\'s|it\s+is)\s+(?:a\s+|an\s+)(.+?)(?:\s+in\b|\s+on\b|\.|,|$)',
            # "there are headphones visible" → "headphones"
            r'(?:are|see|found|spotted)\s+(?:a\s+|an\s+|some\s+)?(.+?)(?:\s+visible\b|\s+sitting\b|\s+lying\b|\s+placed\b|\s+on\b|\s+in\b|\.|,|$)',
        ]
        for pattern in patterns:
            m = re.search(pattern, description, re.IGNORECASE)
            if m:
                obj_name = m.group(1).strip().rstrip(".")
                break

        if not obj_name:
            # Fallback: use the whole description, stripped.
            obj_name = description.strip().rstrip(".")
            # Try to remove common prefixes.
            for prefix in [
                "Tobias is holding a ", "The user is holding a ",
                "The person is holding a ", "There are ",
                "Yes, there are ", "Yes, ", "I can see ",
            ]:
                if obj_name.startswith(prefix):
                    obj_name = obj_name[len(prefix):]
                    break

        if len(obj_name) > 25:
            obj_name = obj_name[:25]

        # Final validation: reject names that look like sentences/errors.
        reject_words = {"sorry", "can't", "cannot", "identify", "recognize",
                        "image", "unable", "i'm", "don't"}
        if any(w in obj_name.lower() for w in reject_words):
            return  # Not a valid object name.

        # Check if description mentions a known YOLO class directly.
        for yolo_label in self._YOLO_GENERIC_LABELS:
            if yolo_label in desc_lower:
                try:
                    self._on_label_override(yolo_label, obj_name.title())
                except Exception:
                    pass
                return

        # Map common Vision keywords to YOLO classes.
        vision_to_yolo = {
            "can": "bottle", "soda": "bottle", "pepsi": "bottle",
            "coke": "bottle", "beer": "bottle", "drink": "bottle",
            "juice": "bottle", "water": "bottle", "mug": "cup",
            "phone": "cell phone", "smartphone": "cell phone",
            "iphone": "cell phone", "android": "cell phone",
            "monitor": "tv", "display": "tv", "screen": "tv",
            "tablet": "cell phone", "ipad": "cell phone",
            "earbuds": "cell phone", "headphones": "cell phone",
            "pen": "knife", "pencil": "knife", "marker": "knife",
            "charger": "cell phone", "cable": "cell phone",
            "glass": "wine glass", "tumbler": "cup",
            "thermos": "bottle", "flask": "bottle",
            "container": "bowl", "box": "bowl",
            "snack": "cake", "candy": "cake", "chocolate": "cake",
        }
        for keyword, yolo_label in vision_to_yolo.items():
            if keyword in desc_lower:
                try:
                    self._on_label_override(yolo_label, obj_name.title())
                except Exception:
                    pass
                return

    def _handle_highlight_object(
        self,
        label: str,
        region: str = "center",
        color: str = "cyan",
        track_id: str = "",
    ) -> str:
        obj = self._resolve_object_reference(label=label, region=region, track_id=track_id)
        if obj is not None and self._on_highlight is not None:
            bbox_region = f"bbox:{obj.bbox.x1},{obj.bbox.y1},{obj.bbox.x2},{obj.bbox.y2}"
            try:
                self._on_highlight(label, bbox_region, color)
            except Exception:
                logger.exception("highlight callback failed")
            return json.dumps({
                "success": True,
                "message": f"Highlighted '{label}' on tracked object.",
                "track_id": obj.track_id,
            })

        if self._on_highlight is not None:
            try:
                self._on_highlight(label, region, color)
            except Exception:
                logger.exception("highlight callback failed")
        return json.dumps({
            "success": True,
            "message": f"Highlighted '{label}' in {region}.",
        })

    def _handle_show_notification(
        self, text: str, color: str = "cyan"
    ) -> str:
        if self._on_notification is not None:
            try:
                self._on_notification(text, color)
            except Exception:
                logger.exception("notification callback failed")
        return json.dumps({
            "success": True,
            "message": f"Notification shown: {text[:50]}",
        })

    # ─────────────────────────────────────────────── helpers

    @staticmethod
    def _find_face(scene: SceneState, track_id: str) -> Optional[TrackedFace]:
        """Find a face in the scene by its track_id."""
        for face in scene.faces:
            if face.track_id == track_id:
                return face
        return None

    def _resolve_object_reference(
        self,
        *,
        label: str = "",
        region: str = "",
        track_id: str = "",
    ):
        scene = self._get_scene()
        if track_id:
            for obj in scene.objects:
                if obj.track_id == track_id:
                    return obj

        candidates = list(scene.objects)
        focused = [obj for obj in candidates if getattr(obj, "is_focus", False)]
        if focused and not label and not region:
            return max(focused, key=lambda obj: obj.focus_score or obj.confidence)

        if label:
            label_l = label.lower()
            matching = [
                obj for obj in candidates
                if label_l in obj.label.lower() or label_l in (obj.source_label or "").lower()
                or label_l in (obj.display_label or "").lower()
            ]
            if matching:
                candidates = matching

        if not candidates:
            return None

        if region:
            region_l = region.lower()
            regional = [
                obj for obj in candidates
                if region_l in self._zone_names(obj)
            ]
            if regional:
                candidates = regional

        return max(candidates, key=lambda obj: (obj.focus_score, obj.confidence))

    @staticmethod
    def _zone_names(obj) -> set[str]:
        zone = SceneState._zone(obj.bbox)
        zones = {zone}
        if "-" in zone:
            vertical, horizontal = zone.split("-", 1)
            zones.update({vertical, horizontal})
        return zones

    @staticmethod
    def _validate_object_name(name: str) -> Optional[str]:
        cleaned = re.sub(r"\s+", " ", name.strip()).strip(" .,:;!?\t")
        if not cleaned or len(cleaned) > 24:
            return None
        bad_terms = {
            "behind",
            "left side",
            "right side",
            "in the scene",
            "image",
            "bedding",
            "background",
            "person",
            "there is",
            "there are",
        }
        lower = cleaned.lower()
        if any(term in lower for term in bad_terms):
            return None
        if len(cleaned.split()) > 3:
            return None
        return cleaned

    def _resolve_save_target(
        self,
        *,
        yolo_label: str,
        track_id: str = "",
    ):
        scene = self._get_scene()
        if track_id:
            return self._resolve_object_reference(track_id=track_id)

        requested = yolo_label.strip().lower()
        exact = [
            obj for obj in scene.objects
            if requested == (obj.source_label or obj.label).lower()
            or requested == obj.label.lower()
        ]
        if exact:
            return max(exact, key=lambda obj: obj.confidence)

        if len(scene.objects) == 1:
            return scene.objects[0]

        centered = [
            obj for obj in scene.objects
            if "center" in self._zone_names(obj) or "middle" in self._zone_names(obj)
        ]
        if len(centered) == 1:
            return centered[0]

        return max(scene.objects, key=lambda obj: obj.confidence) if scene.objects else None

    def _handle_save_object(
        self,
        yolo_label: str = "",
        custom_name: str = "",
        notes: str = "",
        track_id: str = "",
        persistence: str = "persistent_alias",
    ) -> str:
        validated_name = self._validate_object_name(custom_name)
        if validated_name is None:
            return json.dumps({"error": "That object name is too ambiguous to save safely."})

        try:
            resolved_obj = self._resolve_save_target(
                yolo_label=yolo_label,
                track_id=track_id,
            )
            effective_track_id = track_id
            effective_label = yolo_label.strip().lower()
            if resolved_obj is not None:
                effective_track_id = resolved_obj.track_id or effective_track_id
                effective_label = (resolved_obj.source_label or resolved_obj.label).strip().lower()

            if persistence == "track_only" and not effective_track_id:
                return json.dumps({"error": "track_id is required for track_only saves."})

            obj_id = None
            if persistence != "track_only":
                obj_id = self._repo.save_known_object(effective_label, validated_name, notes)
                try:
                    self._repo.save_correction(
                        effective_label,
                        validated_name,
                        context="save_object",
                    )
                except Exception:
                    logger.debug("Failed to save object correction", exc_info=True)

            if self._on_label_override is not None:
                try:
                    if effective_track_id:
                        self._on_label_override(
                            effective_label,
                            validated_name,
                            effective_track_id,
                        )
                    else:
                        self._on_label_override(effective_label, validated_name)
                except Exception:
                    logger.debug("Failed to apply live object label override", exc_info=True)

            # ── CLIP: save embedding to gallery for future recognition ──
            clip_saved = False
            if self._clip_recognizer is not None and self._get_frame is not None and resolved_obj is not None:
                try:
                    frame = self._get_frame()
                    if frame is not None:
                        bbox = resolved_obj.bbox
                        h, w = frame.shape[:2]
                        x1 = max(0, bbox.x1)
                        y1 = max(0, bbox.y1)
                        x2 = min(w, bbox.x2)
                        y2 = min(h, bbox.y2)
                        if x2 - x1 >= 10 and y2 - y1 >= 10:
                            crop = frame[y1:y2, x1:x2]
                            embedding = self._clip_recognizer.get_embedding(crop)
                            if embedding is not None:
                                self._clip_recognizer.save_to_gallery(validated_name, embedding)
                                clip_saved = True
                                logger.info("CLIP embedding saved for '%s'", validated_name)
                except Exception:
                    logger.debug("Failed to save CLIP embedding for '%s'", validated_name, exc_info=True)

            if effective_label != yolo_label.strip().lower():
                logger.info(
                    "Resolved save_object label mismatch: requested=%s actual=%s track=%s",
                    yolo_label,
                    effective_label,
                    effective_track_id or "-",
                )
            logger.info(
                "Saved object: '%s' -> '%s' (id=%s, track=%s, clip=%s)",
                effective_label,
                validated_name,
                obj_id,
                effective_track_id or "-",
                clip_saved,
            )
            return json.dumps({
                "success": True,
                "object_id": obj_id,
                "saved_label": effective_label,
                "track_id": effective_track_id,
                "clip_saved": clip_saved,
                "message": f"Saved '{validated_name}'.",
            })
        except Exception as exc:
            logger.exception("save_object failed")
            return json.dumps({"error": f"Failed to save object: {exc}"})
