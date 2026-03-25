"""Scene context manager for the AI assistant.

Tracks the live camera scene and decides when the AI's system prompt
needs to be refreshed because the scene has changed materially.
"""

from __future__ import annotations

import copy
import logging
import threading
from collections import deque
from typing import List, Optional, Set

from core.ai.prompts import get_system_prompt
from core.types import MotionEvent, ObjectDetection, SceneState, TrackedFace

logger = logging.getLogger(__name__)


class SceneContextManager:
    """Maintains a view of the current scene and detects meaningful changes.

    A "material" change is any of:
    * A new face appeared that was not in the previous snapshot.
    * A face left the frame.
    * A previously unknown face has been identified (person_id set).
    * A new object label appeared or an existing one disappeared.

    The manager also tracks which unknown faces have already been
    announced to the AI so the assistant does not repeatedly ask about
    the same person.

    Thread Safety
    -------------
    ``update_faces`` is called from the vision thread while
    ``get_update_if_changed`` may be called from the async voice loop.
    A lock protects shared state.  All returned objects are deep copies
    so the caller cannot mutate internal state.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()

        self._faces: List[TrackedFace] = []
        self._prev_track_ids: Set[str] = set()
        self._prev_known_ids: Set[str] = set()  # track_ids that were already known

        # Track IDs for which we already sent an "I see someone new" prompt.
        self._announced_unknown: Set[str] = set()

        self._scene_changed = False

        # Object detection state.
        self._objects: List[ObjectDetection] = []
        self._prev_object_signatures: Set[str] = set()
        self._focused_object_track_id: Optional[str] = None

        # Motion detection state (keep last 5 events).
        self._motion_events: deque[MotionEvent] = deque(maxlen=5)

        # Memory context string (set externally).
        self._memory_context: str = ""

    # ------------------------------------------------------------------ public

    def update_faces(self, faces: List[TrackedFace]) -> None:
        """Replace the current face list with a fresh snapshot.

        Called every time the face-tracking pipeline produces an update.
        """
        with self._lock:
            current_ids = {f.track_id for f in faces}
            current_known = {f.track_id for f in faces if f.is_known}

            new_faces = current_ids - self._prev_track_ids
            lost_faces = self._prev_track_ids - current_ids
            newly_identified = current_known - self._prev_known_ids

            if new_faces or lost_faces or newly_identified:
                self._scene_changed = True

            # Clean announced set: remove faces no longer visible.
            self._announced_unknown -= lost_faces

            self._faces = list(faces)
            self._prev_track_ids = current_ids
            self._prev_known_ids = current_known

    def update_objects(self, objects: List[ObjectDetection]) -> None:
        """Replace the current object list with a fresh snapshot.

        Called when the object detector produces an update.
        """
        with self._lock:
            current_signatures = {
                f"{obj.track_id or '-'}:{obj.source_label or obj.label}:{obj.display_label or obj.label}:{obj.identity_status}"
                for obj in objects
            }
            focused_track_id = next(
                (obj.track_id for obj in objects if getattr(obj, "is_focus", False) and obj.track_id),
                None,
            )
            if (
                current_signatures != self._prev_object_signatures
                or focused_track_id != self._focused_object_track_id
            ):
                self._scene_changed = True
            self._prev_object_signatures = current_signatures
            self._focused_object_track_id = focused_track_id
            self._objects = list(objects)

    def update_motion(self, event: MotionEvent) -> None:
        """Record a motion event (keeps last 5).

        Called when the motion detector fires.
        """
        with self._lock:
            self._motion_events.append(event)
            # Motion alone doesn't trigger a scene change push to avoid
            # excessive updates -- it's informational context only.

    def set_memory_context(self, context: str) -> None:
        """Update the memory context string for prompt generation."""
        with self._lock:
            if context != self._memory_context:
                self._memory_context = context
                self._scene_changed = True

    def get_update_if_changed(self) -> Optional[str]:
        """Return an updated system prompt if the scene has changed.

        Returns ``None`` if the scene is the same as the last time this
        method returned a prompt, so the caller can skip a session update.
        """
        with self._lock:
            if not self._scene_changed:
                return None

            self._scene_changed = False
            scene = self._build_scene()
            return get_system_prompt(
                scene.describe(),
                memory_context=self._memory_context,
            )

    def get_current_scene(self) -> SceneState:
        """Return a ``SceneState`` snapshot of the current faces + objects.

        Returns a deep copy so the caller cannot mutate internal state.
        """
        with self._lock:
            return self._build_scene()

    def get_unannounced_unknown_faces(self) -> List[TrackedFace]:
        """Return unknown faces that have NOT yet been announced to the AI.

        After calling this the returned faces are marked as announced.
        Returns deep copies so the caller cannot mutate internal state.
        """
        with self._lock:
            result: List[TrackedFace] = []
            for f in self._faces:
                if not f.is_known and f.track_id not in self._announced_unknown:
                    result.append(copy.copy(f))
                    self._announced_unknown.add(f.track_id)
            return result

    def mark_announced(self, track_id: str) -> None:
        """Explicitly mark a face as having been announced."""
        with self._lock:
            self._announced_unknown.add(track_id)

    # ---------------------------------------------------------------- internal

    def _build_scene(self) -> SceneState:
        """Construct a ``SceneState`` from the current face + object + motion list.

        Must be called while holding ``self._lock``.
        Returns a snapshot with copied face objects.
        """
        copied_faces = [copy.copy(f) for f in self._faces]
        copied_objects = [copy.copy(o) for o in self._objects]
        copied_motion = [copy.copy(m) for m in self._motion_events]
        return SceneState(
            faces=copied_faces,
            objects=copied_objects,
            motion_events=copied_motion,
            focused_object_track_id=self._focused_object_track_id,
        )
