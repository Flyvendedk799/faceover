"""Shared data types for FaceVoice."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np


@dataclass
class BBox:
    """Face bounding box in pixel coordinates."""
    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self) -> None:
        """Validate and clamp coordinates so that x1 < x2 and y1 < y2."""
        if self.x1 > self.x2:
            self.x1, self.x2 = self.x2, self.x1
        if self.y1 > self.y2:
            self.y1, self.y2 = self.y2, self.y1

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def area(self) -> int:
        return self.width * self.height

    def iou(self, other: "BBox") -> float:
        """Intersection over Union with another bounding box."""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)

        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = self.area + other.area - inter

        return inter / union if union > 0 else 0.0


@dataclass
class Detection:
    """A single face detection from the detector."""
    bbox: BBox
    confidence: float
    landmarks: Optional[np.ndarray] = None  # 5x2 facial landmarks
    embedding: Optional[np.ndarray] = None  # 512-dim from InsightFace (if available)
    age: int = 0                             # Estimated age (0 = unknown)
    gender: str = ""                         # "M" or "F" or "" (unknown)

    def __post_init__(self) -> None:
        """Clamp confidence to [0, 1]."""
        self.confidence = max(0.0, min(1.0, self.confidence))


@dataclass
class TrackedFace:
    """A face being tracked across frames."""
    track_id: str
    bbox: BBox
    confidence: float
    embedding: Optional[np.ndarray] = None
    person_id: Optional[int] = None
    person_name: Optional[str] = None
    match_score: float = 0.0
    first_seen: datetime = field(default_factory=datetime.now)
    last_seen: datetime = field(default_factory=datetime.now)
    frame_count: int = 0
    is_new: bool = True  # Not yet in database
    age: int = 0          # Estimated age (0 = unknown)
    gender: str = ""      # "M" or "F" or ""
    engagement: float = 0.0  # 0.0-1.0 engagement score

    @property
    def is_known(self) -> bool:
        return self.person_id is not None

    @property
    def seconds_visible(self) -> float:
        return (self.last_seen - self.first_seen).total_seconds()


@dataclass
class PersonRecord:
    """A person stored in the database."""
    id: int
    name: str
    notes: str = ""
    first_seen: Optional[datetime] = None
    last_seen: Optional[datetime] = None
    times_seen: int = 0


# ── Vision types ──────────────────────────────────────────────────


@dataclass
class ObjectDetection:
    """A detected object (non-face) from YOLO."""
    label: str
    confidence: float
    bbox: BBox
    class_id: int = 0
    track_id: Optional[str] = None
    source_label: Optional[str] = None
    display_label: Optional[str] = None
    identity_status: str = "generic"
    focus_score: float = 0.0
    persistence_scope: str = "ephemeral"
    last_confirmed_name: Optional[str] = None
    is_focus: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        self.confidence = max(0.0, min(1.0, self.confidence))
        if self.source_label is None:
            self.source_label = self.label
        if self.display_label is None:
            self.display_label = self.label
        self.focus_score = max(0.0, min(1.0, self.focus_score))


@dataclass
class ObjectReference:
    """Shared object reference used by tools and UI actions."""
    track_id: str = ""
    label: str = ""
    region: str = ""
    source: str = ""


@dataclass
class ObjectActivity:
    """Activity event for object-related assistant timeline entries."""
    kind: str
    summary: str
    track_id: Optional[str] = None
    status: str = "info"
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class MotionEvent:
    """A significant motion detected between frames."""
    region: BBox
    magnitude: float  # 0.0-1.0
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class SceneDescription:
    """A rich scene description from GPT-4o Vision or YOLO."""
    text: str
    objects: list[ObjectDetection] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
    source: str = "yolo"  # "yolo" or "gpt4o"


# ── Memory types ─────────────────────────────────────────────────


@dataclass
class MemoryRecord:
    """A stored memory (conversation, fact, observation, preference)."""
    id: Optional[int] = None
    content: str = ""
    memory_type: str = "conversation"  # conversation, fact, observation, preference
    importance: float = 0.5  # 0.0-1.0
    person_id: Optional[int] = None
    timestamp: datetime = field(default_factory=datetime.now)
    embedding: Optional[np.ndarray] = None


@dataclass
class SessionRecord:
    """A session record for cross-session memory."""
    id: Optional[int] = None
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    summary: str = ""


@dataclass
class FactRecord:
    """A structured fact extracted from conversation."""
    id: Optional[int] = None
    subject: str = ""
    predicate: str = ""
    object_val: str = ""
    confidence: float = 0.8
    source_memory_id: Optional[int] = None
    person_id: Optional[int] = None


# ── Scene state ──────────────────────────────────────────────────


@dataclass
class SceneState:
    """Current state of the visible scene for AI context."""
    faces: list[TrackedFace] = field(default_factory=list)
    objects: list[ObjectDetection] = field(default_factory=list)
    motion_events: list[MotionEvent] = field(default_factory=list)
    scene_description: Optional[str] = None
    focused_object_track_id: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def known_faces(self) -> list[TrackedFace]:
        return [f for f in self.faces if f.is_known]

    @property
    def unknown_faces(self) -> list[TrackedFace]:
        return [f for f in self.faces if not f.is_known]

    @staticmethod
    def _zone(bbox: "BBox", frame_w: int = 640, frame_h: int = 480) -> str:
        """Return a human-readable zone name for a bounding box center."""
        cx, cy = bbox.center
        # Horizontal: left / center / right
        if cx < frame_w * 0.33:
            h = "left"
        elif cx > frame_w * 0.66:
            h = "right"
        else:
            h = "center"
        # Vertical: top / middle / bottom
        if cy < frame_h * 0.33:
            v = "top"
        elif cy > frame_h * 0.66:
            v = "bottom"
        else:
            v = "middle"
        if v == "middle":
            return h
        return f"{v}-{h}"

    def describe(self) -> str:
        """Build a text description of the current scene for the AI."""
        sections: list[str] = []

        # Faces
        if self.faces:
            face_lines = []
            for f in self.faces:
                # Build attribute string (age/gender if available).
                attrs = []
                if f.age > 0:
                    attrs.append(f"~{f.age}y")
                if f.gender:
                    attrs.append(f.gender)
                attr_str = f" ({', '.join(attrs)})" if attrs else ""

                zone = self._zone(f.bbox)
                if f.is_known:
                    engage = "engaged" if f.engagement > 0.6 else "passive"
                    face_lines.append(
                        f"- Face #{f.track_id}: \"{f.person_name}\"{attr_str} "
                        f"at {zone} (known, conf {f.match_score:.2f}, {engage}), "
                        f"visible for {f.seconds_visible:.0f}s"
                    )
                else:
                    face_lines.append(
                        f"- Face #{f.track_id}: Unknown{attr_str} at {zone}, "
                        f"visible for {f.seconds_visible:.0f}s"
                    )
            sections.append("People:\n" + "\n".join(face_lines))

            # Group context: note when multiple known people are present.
            known = [f for f in self.faces if f.is_known and f.person_name]
            if len(known) >= 2:
                names = [f.person_name for f in known]
                sections.append(f"Group present: {', '.join(names)}")

        # Objects (with spatial zones)
        if self.objects:
            obj_parts = []
            focused_label = None
            for obj in self.objects:
                zone = self._zone(obj.bbox)
                display = obj.display_label or obj.label
                source = obj.source_label or obj.label
                if obj.is_focus:
                    focused_label = display
                if display != source:
                    obj_parts.append(
                        f"{display} [{source}] ({zone}, {obj.identity_status})"
                    )
                else:
                    obj_parts.append(f"{display} ({zone}, {obj.identity_status})")
            sections.append("Objects visible: " + ", ".join(obj_parts))
            if focused_label:
                sections.append(f"Focused object: {focused_label}")

        # Motion
        if self.motion_events:
            sections.append(
                f"Motion detected: {len(self.motion_events)} region(s), "
                f"max magnitude {max(m.magnitude for m in self.motion_events):.2f}"
            )

        # GPT-4o description
        if self.scene_description:
            sections.append(f"Scene analysis: {self.scene_description}")

        if not sections:
            return "No faces or objects currently visible."

        return "\n".join(sections)
