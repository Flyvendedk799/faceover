"""Database models for FaceVoice.

Re-exports the canonical data types from core.types and defines
DB-specific constants.  All dataclasses live in core/types.py so the
rest of the codebase never imports from this module directly for types.
"""

from core.types import (
    PersonRecord, BBox, Detection, TrackedFace, SceneState,
    MemoryRecord, SessionRecord, FactRecord,
)

# ── DB-specific constants ────────────────────────────────────────────

SCHEMA_VERSION = 1

TABLE_PERSONS = "persons"
TABLE_FACE_EMBEDDINGS = "face_embeddings"
TABLE_SIGHTINGS = "sightings"
TABLE_CONVERSATIONS = "conversations"
TABLE_MEMORIES = "memories"
TABLE_SESSIONS = "sessions"
TABLE_FACTS = "facts"

# NumPy dtype used when serialising / deserialising face embeddings.
EMBEDDING_DTYPE = "float32"

__all__ = [
    "PersonRecord",
    "BBox",
    "Detection",
    "TrackedFace",
    "SceneState",
    "SCHEMA_VERSION",
    "TABLE_PERSONS",
    "TABLE_FACE_EMBEDDINGS",
    "TABLE_SIGHTINGS",
    "TABLE_CONVERSATIONS",
    "TABLE_MEMORIES",
    "TABLE_SESSIONS",
    "TABLE_FACTS",
    "EMBEDDING_DTYPE",
    "MemoryRecord",
    "SessionRecord",
    "FactRecord",
]
