"""SQLite repository for FaceVoice person and sighting data.

Thread-safe, auto-creates schema on first use.  Embeddings are stored as
raw ``float32`` byte blobs for zero-copy round-tripping with NumPy.

Usage::

    from config import DB_PATH
    from core.db.repository import FaceRepository

    repo = FaceRepository(DB_PATH)
    pid = repo.save_person("Alice", embedding_array)
    repo.update_last_seen(pid)
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from core.types import FactRecord, MemoryRecord, PersonRecord, SessionRecord
from core.db.models import EMBEDDING_DTYPE

logger = logging.getLogger(__name__)

# ── SQL DDL ──────────────────────────────────────────────────────────

_CREATE_TABLES = """
CREATE TABLE IF NOT EXISTS persons (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL,
    notes       TEXT    NOT NULL DEFAULT '',
    first_seen  TEXT,
    last_seen   TEXT,
    times_seen  INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS face_embeddings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id   INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    embedding   BLOB    NOT NULL,
    quality     REAL    NOT NULL DEFAULT 0.0,
    source      TEXT    NOT NULL DEFAULT '',
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS sightings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id   INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    seen_at     TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    duration_s  REAL    NOT NULL DEFAULT 0.0,
    confidence  REAL    NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS conversations (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    role              TEXT    NOT NULL,
    content           TEXT    NOT NULL,
    related_person_id INTEGER REFERENCES persons(id) ON DELETE SET NULL,
    created_at        TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_face_embeddings_person
    ON face_embeddings(person_id);
CREATE INDEX IF NOT EXISTS idx_sightings_person
    ON sightings(person_id);
CREATE INDEX IF NOT EXISTS idx_conversations_person
    ON conversations(related_person_id);

CREATE TABLE IF NOT EXISTS memories (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    content     TEXT    NOT NULL,
    memory_type TEXT    NOT NULL DEFAULT 'conversation',
    importance  REAL    NOT NULL DEFAULT 0.5,
    person_id   INTEGER REFERENCES persons(id) ON DELETE SET NULL,
    embedding   BLOB,
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    start_time  TEXT    NOT NULL,
    end_time    TEXT,
    summary     TEXT    NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS facts (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    subject           TEXT    NOT NULL,
    predicate         TEXT    NOT NULL,
    object_val        TEXT    NOT NULL,
    confidence        REAL    NOT NULL DEFAULT 0.8,
    source_memory_id  INTEGER REFERENCES memories(id) ON DELETE SET NULL,
    person_id         INTEGER REFERENCES persons(id) ON DELETE SET NULL,
    created_at        TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS known_objects (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    yolo_label  TEXT    NOT NULL UNIQUE,
    custom_name TEXT    NOT NULL,
    notes       TEXT    NOT NULL DEFAULT '',
    first_seen  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    last_seen   TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    times_seen  INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_known_objects_yolo ON known_objects(yolo_label);

CREATE TABLE IF NOT EXISTS relationships (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id_a         INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    person_id_b         INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    times_seen_together INTEGER NOT NULL DEFAULT 1,
    first_seen_together TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    last_seen_together  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    UNIQUE(person_id_a, person_id_b)
);

CREATE INDEX IF NOT EXISTS idx_relationships_a ON relationships(person_id_a);
CREATE INDEX IF NOT EXISTS idx_relationships_b ON relationships(person_id_b);

CREATE TABLE IF NOT EXISTS object_corrections (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    yolo_label   TEXT    NOT NULL,
    actual_label TEXT    NOT NULL,
    context      TEXT    NOT NULL DEFAULT '',
    created_at   TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS class_accuracy (
    yolo_label    TEXT PRIMARY KEY,
    correct_count INTEGER NOT NULL DEFAULT 0,
    total_count   INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS object_gallery (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    label       TEXT    NOT NULL,
    embedding   BLOB    NOT NULL,
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE INDEX IF NOT EXISTS idx_object_gallery_label ON object_gallery(label);

CREATE INDEX IF NOT EXISTS idx_memories_person ON memories(person_id);
CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_memories_person_created ON memories(person_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_facts_subject ON facts(subject);
CREATE INDEX IF NOT EXISTS idx_facts_person ON facts(person_id);
CREATE INDEX IF NOT EXISTS idx_sessions_start ON sessions(start_time DESC);
"""


def _utcnow() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_dt(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp stored in the DB, or return *None*."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


class FaceRepository:
    """SQLite-backed store for persons, face embeddings, sightings, and
    conversation history.

    Parameters
    ----------
    db_path : str | Path
        Path to the SQLite database file.  Parent directories are created
        automatically if they don't exist.
    """

    # ------------------------------------------------------------------ init

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()

        self._conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
            detect_types=sqlite3.PARSE_DECLTYPES,
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA cache_size=-8000")      # 8MB cache
        self._conn.execute("PRAGMA synchronous=NORMAL")     # faster writes
        self._conn.execute("PRAGMA journal_size_limit=1048576")  # 1MB journal cap
        self._conn.row_factory = sqlite3.Row

        self._create_tables()
        logger.info("FaceRepository ready  db=%s", self._db_path)

    def _create_tables(self) -> None:
        """Ensure all tables and indices exist."""
        self._conn.executescript(_CREATE_TABLES)

    # -------------------------------------------------------------- embeddings

    def get_all_embeddings(self) -> List[Tuple[int, str, np.ndarray]]:
        """Return every stored face embedding joined with the person's name.

        Returns
        -------
        list of (person_id, name, embedding)
            *embedding* is a 1-D ``float32`` NumPy array.
        """
        with self._lock:
            try:
                sql = """
                    SELECT fe.person_id, p.name, fe.embedding
                    FROM face_embeddings fe
                    JOIN persons p ON p.id = fe.person_id
                    ORDER BY fe.person_id, fe.id
                """
                rows = self._conn.execute(sql).fetchall()
                results: List[Tuple[int, str, np.ndarray]] = []
                for row in rows:
                    emb = np.frombuffer(row["embedding"], dtype=EMBEDDING_DTYPE).copy()
                    results.append((row["person_id"], row["name"], emb))
                return results
            except sqlite3.Error:
                logger.exception("Database error in get_all_embeddings")
                raise

    def add_embedding(
        self,
        person_id: int,
        embedding: np.ndarray,
        quality: float = 0.0,
        source: str = "",
    ) -> int:
        """Store an additional face embedding for an existing person.

        Parameters
        ----------
        person_id : int
            Must reference an existing ``persons`` row.
        embedding : np.ndarray
            1-D face embedding vector.
        quality : float
            Optional quality score of the source image.
        source : str
            Optional descriptor of where the embedding came from.

        Returns
        -------
        int
            The new ``face_embeddings.id``.
        """
        with self._lock:
            try:
                blob = embedding.astype(EMBEDDING_DTYPE).tobytes()
                with self._conn:
                    cur = self._conn.execute(
                        """
                        INSERT INTO face_embeddings (person_id, embedding, quality, source)
                        VALUES (?, ?, ?, ?)
                        """,
                        (person_id, blob, quality, source),
                    )
                logger.debug("Added embedding for person_id=%d  quality=%.2f", person_id, quality)
                return cur.lastrowid  # type: ignore[return-value]
            except sqlite3.Error:
                logger.exception("Database error in add_embedding for person_id=%d", person_id)
                raise

    def get_embedding_count(self, person_id: int) -> int:
        """Return the number of face embeddings stored for a person."""
        with self._lock:
            try:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM face_embeddings WHERE person_id = ?",
                    (person_id,),
                ).fetchone()
                return row["cnt"] if row else 0
            except sqlite3.Error:
                return 0

    # ----------------------------------------------------------- known objects

    def save_known_object(
        self, yolo_label: str, custom_name: str, notes: str = ""
    ) -> int:
        """Save or update a known object label mapping."""
        with self._lock:
            try:
                existing = self._conn.execute(
                    "SELECT id FROM known_objects WHERE yolo_label = ?",
                    (yolo_label,),
                ).fetchone()
                with self._conn:
                    if existing:
                        self._conn.execute(
                            """UPDATE known_objects
                               SET custom_name = ?, notes = ?,
                                   last_seen = strftime('%Y-%m-%dT%H:%M:%fZ','now'),
                                   times_seen = times_seen + 1
                               WHERE id = ?""",
                            (custom_name, notes, existing["id"]),
                        )
                        return existing["id"]
                    else:
                        cur = self._conn.execute(
                            """INSERT INTO known_objects (yolo_label, custom_name, notes)
                               VALUES (?, ?, ?)""",
                            (yolo_label, custom_name, notes),
                        )
                        return cur.lastrowid
            except sqlite3.Error:
                logger.exception("Database error in save_known_object")
                raise

    def get_all_known_objects(self) -> list:
        """Return startup-safe object mappings as (yolo_label, custom_name) tuples.

        Multiple YOLO classes CAN map to the same custom name (e.g. both
        'cup' and 'bottle' → 'Coca-Cola Can').  But each YOLO class only
        gets ONE custom name — the most recently/frequently used.
        """
        with self._lock:
            try:
                rows = self._conn.execute(
                    """SELECT yolo_label, custom_name, times_seen, last_seen
                       FROM known_objects
                       ORDER BY times_seen DESC, last_seen DESC, id DESC"""
                ).fetchall()
                # Deduplicate by yolo_label — keep the highest-ranked row
                # (already sorted by times_seen DESC).
                chosen: dict[str, tuple[str, str]] = {}
                for row in rows:
                    yolo = (row["yolo_label"] or "").strip().lower()
                    custom = (row["custom_name"] or "").strip()
                    if not yolo or not custom:
                        continue
                    if yolo not in chosen:
                        chosen[yolo] = (row["yolo_label"], custom)
                return list(chosen.values())
            except sqlite3.Error:
                logger.exception("Database error in get_all_known_objects")
                return []

    def lookup_object(self, name: str) -> Optional[dict]:
        """Look up a known object by custom name (case-insensitive partial match)."""
        with self._lock:
            try:
                row = self._conn.execute(
                    """SELECT * FROM known_objects
                       WHERE custom_name LIKE ? OR yolo_label LIKE ?
                       LIMIT 1""",
                    (f"%{name}%", f"%{name}%"),
                ).fetchone()
                if row:
                    return dict(row)
                return None
            except sqlite3.Error:
                return None

    # --------------------------------------------------------- object gallery (CLIP)

    def save_object_gallery(self, label: str, embedding: np.ndarray) -> int:
        """Save a CLIP object embedding to the gallery.

        Parameters
        ----------
        label : str
            The object name/label.
        embedding : np.ndarray
            CLIP image embedding vector (float32).

        Returns
        -------
        int
            The new ``object_gallery.id``.
        """
        with self._lock:
            try:
                blob = embedding.astype(np.float32).tobytes()
                with self._conn:
                    cur = self._conn.execute(
                        """INSERT INTO object_gallery (label, embedding)
                           VALUES (?, ?)""",
                        (label, blob),
                    )
                logger.debug("Saved CLIP gallery embedding for '%s'", label)
                return cur.lastrowid  # type: ignore[return-value]
            except sqlite3.Error:
                logger.exception("Database error in save_object_gallery")
                raise

    def get_all_object_gallery(self) -> List[Tuple[str, np.ndarray]]:
        """Return all CLIP gallery embeddings as (label, embedding) tuples.

        Returns
        -------
        list of (label, embedding)
            *embedding* is a 1-D ``float32`` NumPy array.
        """
        with self._lock:
            try:
                rows = self._conn.execute(
                    "SELECT label, embedding FROM object_gallery ORDER BY label, id"
                ).fetchall()
                results: List[Tuple[str, np.ndarray]] = []
                for row in rows:
                    emb = np.frombuffer(row["embedding"], dtype=np.float32).copy()
                    results.append((row["label"], emb))
                return results
            except sqlite3.Error:
                logger.exception("Database error in get_all_object_gallery")
                return []

    # -------------------------------------------------------------- relationships

    def record_co_occurrence(self, person_id_a: int, person_id_b: int) -> None:
        """Record that two people were seen together. Creates or increments."""
        # Always store with smaller id first for uniqueness.
        a, b = min(person_id_a, person_id_b), max(person_id_a, person_id_b)
        if a == b:
            return
        with self._lock:
            try:
                with self._conn:
                    self._conn.execute(
                        """INSERT INTO relationships (person_id_a, person_id_b)
                           VALUES (?, ?)
                           ON CONFLICT(person_id_a, person_id_b) DO UPDATE SET
                               times_seen_together = times_seen_together + 1,
                               last_seen_together = strftime('%Y-%m-%dT%H:%M:%fZ','now')
                        """,
                        (a, b),
                    )
            except sqlite3.Error:
                logger.debug("Failed to record co-occurrence", exc_info=True)

    def get_relationships(self, person_id: int) -> list:
        """Get all people seen with this person, sorted by frequency."""
        with self._lock:
            try:
                rows = self._conn.execute(
                    """SELECT r.*, p.name AS partner_name
                       FROM relationships r
                       JOIN persons p ON p.id = CASE
                           WHEN r.person_id_a = ? THEN r.person_id_b
                           ELSE r.person_id_a END
                       WHERE r.person_id_a = ? OR r.person_id_b = ?
                       ORDER BY r.times_seen_together DESC
                       LIMIT 10""",
                    (person_id, person_id, person_id),
                ).fetchall()
                return [dict(r) for r in rows]
            except sqlite3.Error:
                logger.debug("Failed to get relationships", exc_info=True)
                return []

    # -------------------------------------------------------- correction learning

    def save_correction(self, yolo_label: str, actual_label: str, context: str = "") -> None:
        """Record that YOLO misidentified an object."""
        with self._lock:
            try:
                with self._conn:
                    self._conn.execute(
                        "INSERT INTO object_corrections (yolo_label, actual_label, context) VALUES (?, ?, ?)",
                        (yolo_label, actual_label, context),
                    )
                    # Update accuracy tracking.
                    self._conn.execute(
                        """INSERT INTO class_accuracy (yolo_label, correct_count, total_count)
                           VALUES (?, 0, 1)
                           ON CONFLICT(yolo_label) DO UPDATE SET total_count = total_count + 1""",
                        (yolo_label,),
                    )
            except sqlite3.Error:
                logger.debug("Failed to save correction", exc_info=True)

    def record_correct_detection(self, yolo_label: str) -> None:
        """Record that YOLO correctly identified an object (user confirmed)."""
        with self._lock:
            try:
                with self._conn:
                    self._conn.execute(
                        """INSERT INTO class_accuracy (yolo_label, correct_count, total_count)
                           VALUES (?, 1, 1)
                           ON CONFLICT(yolo_label) DO UPDATE SET
                               correct_count = correct_count + 1,
                               total_count = total_count + 1""",
                        (yolo_label,),
                    )
            except sqlite3.Error:
                pass

    def get_class_accuracy(self, yolo_label: str) -> float:
        """Return accuracy ratio (0.0-1.0) for a YOLO class. Returns 0.5 if unknown."""
        with self._lock:
            try:
                row = self._conn.execute(
                    "SELECT correct_count, total_count FROM class_accuracy WHERE yolo_label = ?",
                    (yolo_label,),
                ).fetchone()
                if row and row["total_count"] > 0:
                    return row["correct_count"] / row["total_count"]
                return 0.5  # Unknown — assume 50%
            except sqlite3.Error:
                return 0.5

    def get_likely_correction(self, yolo_label: str) -> Optional[str]:
        """Return the most common correction for a YOLO class, or None."""
        with self._lock:
            try:
                row = self._conn.execute(
                    """SELECT actual_label, COUNT(*) as cnt
                       FROM object_corrections
                       WHERE yolo_label = ?
                       GROUP BY actual_label
                       ORDER BY cnt DESC LIMIT 1""",
                    (yolo_label,),
                ).fetchone()
                if row and row["cnt"] >= 2:  # Need at least 2 corrections to trust
                    return row["actual_label"]
                return None
            except sqlite3.Error:
                return None

    # ----------------------------------------------------------------- persons

    def save_person(
        self,
        name: str,
        embedding: np.ndarray,
        notes: str = "",
        quality: float = 0.0,
    ) -> int:
        """Create a new person together with their first face embedding.

        Parameters
        ----------
        name : str
            Display name for the person.
        embedding : np.ndarray
            Initial face embedding vector.
        notes : str
            Free-text notes.
        quality : float
            Quality score of the source image.

        Returns
        -------
        int
            The newly created ``persons.id``.
        """
        with self._lock:
            try:
                now = _utcnow()
                blob = embedding.astype(EMBEDDING_DTYPE).tobytes()
                with self._conn:
                    cur = self._conn.execute(
                        """
                        INSERT INTO persons (name, notes, first_seen, last_seen, times_seen)
                        VALUES (?, ?, ?, ?, 1)
                        """,
                        (name, notes, now, now),
                    )
                    person_id: int = cur.lastrowid  # type: ignore[assignment]
                    self._conn.execute(
                        """
                        INSERT INTO face_embeddings (person_id, embedding, quality, source)
                        VALUES (?, ?, ?, ?)
                        """,
                        (person_id, blob, quality, "initial"),
                    )
                logger.info("Saved new person  id=%d  name=%s", person_id, name)
                return person_id
            except sqlite3.Error:
                logger.exception("Database error in save_person name=%s", name)
                raise

    def update_last_seen(self, person_id: int) -> None:
        """Bump ``last_seen`` to now and increment ``times_seen`` by one."""
        with self._lock:
            try:
                now = _utcnow()
                with self._conn:
                    self._conn.execute(
                        """
                        UPDATE persons
                        SET last_seen  = ?,
                            times_seen = times_seen + 1
                        WHERE id = ?
                        """,
                        (now, person_id),
                    )
            except sqlite3.Error:
                logger.exception("Database error in update_last_seen for person_id=%d", person_id)
                raise

    def get_person(self, person_id: int) -> Optional[PersonRecord]:
        """Fetch a single person by primary key.

        Returns *None* if the id does not exist.
        """
        with self._lock:
            try:
                row = self._conn.execute(
                    "SELECT id, name, notes, first_seen, last_seen, times_seen FROM persons WHERE id = ?",
                    (person_id,),
                ).fetchone()
                if row is None:
                    return None
                return self._row_to_person(row)
            except sqlite3.Error:
                logger.exception("Database error in get_person for person_id=%d", person_id)
                raise

    def get_all_persons(self) -> List[PersonRecord]:
        """Return every person in the database, ordered by name."""
        with self._lock:
            try:
                rows = self._conn.execute(
                    "SELECT id, name, notes, first_seen, last_seen, times_seen FROM persons ORDER BY name"
                ).fetchall()
                return [self._row_to_person(r) for r in rows]
            except sqlite3.Error:
                logger.exception("Database error in get_all_persons")
                raise

    def lookup_by_name(self, name: str) -> Optional[PersonRecord]:
        """Case-insensitive fuzzy name search.

        Uses SQLite ``LIKE`` with wildcards so partial matches work
        (e.g. ``"ali"`` will match ``"Alice"``).  Returns the first
        match ordered alphabetically, or *None*.
        """
        with self._lock:
            try:
                pattern = f"%{name}%"
                row = self._conn.execute(
                    """
                    SELECT id, name, notes, first_seen, last_seen, times_seen
                    FROM persons
                    WHERE name LIKE ? COLLATE NOCASE
                    ORDER BY name
                    LIMIT 1
                    """,
                    (pattern,),
                ).fetchone()
                if row is None:
                    return None
                return self._row_to_person(row)
            except sqlite3.Error:
                logger.exception("Database error in lookup_by_name for name=%s", name)
                raise

    def delete_person(self, person_id: int) -> None:
        """Delete a person and ALL associated data (embeddings, sightings,
        memories, facts, relationships). This is irreversible."""
        with self._lock:
            try:
                with self._conn:
                    self._conn.execute(
                        "DELETE FROM face_embeddings WHERE person_id = ?", (person_id,))
                    self._conn.execute(
                        "DELETE FROM sightings WHERE person_id = ?", (person_id,))
                    self._conn.execute(
                        "DELETE FROM memories WHERE person_id = ?", (person_id,))
                    self._conn.execute(
                        "DELETE FROM facts WHERE person_id = ?", (person_id,))
                    self._conn.execute(
                        "DELETE FROM relationships WHERE person_id_a = ? OR person_id_b = ?",
                        (person_id, person_id))
                    self._conn.execute(
                        "DELETE FROM persons WHERE id = ?", (person_id,))
                logger.info("Deleted person id=%d and all associated data", person_id)
            except sqlite3.Error:
                logger.exception("Failed to delete person id=%d", person_id)
                raise

    # --------------------------------------------------------------- sightings

    def log_sighting(
        self,
        person_id: int,
        duration: float = 0.0,
        confidence: float = 0.0,
    ) -> int:
        """Record a sighting event for a person.

        Parameters
        ----------
        person_id : int
            Person who was sighted.
        duration : float
            Seconds the person was visible in this sighting.
        confidence : float
            Match confidence for this sighting.

        Returns
        -------
        int
            The new ``sightings.id``.
        """
        with self._lock:
            try:
                with self._conn:
                    cur = self._conn.execute(
                        """
                        INSERT INTO sightings (person_id, duration_s, confidence)
                        VALUES (?, ?, ?)
                        """,
                        (person_id, duration, confidence),
                    )
                return cur.lastrowid  # type: ignore[return-value]
            except sqlite3.Error:
                logger.exception("Database error in log_sighting for person_id=%d", person_id)
                raise

    # ----------------------------------------------------------- conversations

    def log_conversation(
        self,
        role: str,
        content: str,
        person_id: Optional[int] = None,
    ) -> int:
        """Append a message to the conversation log.

        Parameters
        ----------
        role : str
            ``"user"``, ``"assistant"``, ``"system"``, etc.
        content : str
            Message body.
        person_id : int, optional
            If the message is related to a specific person.

        Returns
        -------
        int
            The new ``conversations.id``.
        """
        with self._lock:
            try:
                with self._conn:
                    cur = self._conn.execute(
                        """
                        INSERT INTO conversations (role, content, related_person_id)
                        VALUES (?, ?, ?)
                        """,
                        (role, content, person_id),
                    )
                return cur.lastrowid  # type: ignore[return-value]
            except sqlite3.Error:
                logger.exception("Database error in log_conversation")
                raise

    # ------------------------------------------------------------------ stats

    def get_person_stats(self, person_id: int) -> dict:
        """Compute basic statistics for a person.

        Returns
        -------
        dict
            Keys: ``person_id``, ``name``, ``total_sightings``,
            ``total_duration_s``, ``avg_confidence``, ``first_seen``,
            ``last_seen``, ``embedding_count``.  Returns an empty dict
            if the person does not exist.
        """
        with self._lock:
            try:
                person = self.get_person(person_id)
                if person is None:
                    return {}

                sighting_row = self._conn.execute(
                    """
                    SELECT COUNT(*)       AS cnt,
                           COALESCE(SUM(duration_s), 0.0)  AS total_dur,
                           COALESCE(AVG(confidence), 0.0)   AS avg_conf
                    FROM sightings
                    WHERE person_id = ?
                    """,
                    (person_id,),
                ).fetchone()

                emb_count = self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM face_embeddings WHERE person_id = ?",
                    (person_id,),
                ).fetchone()["cnt"]

                return {
                    "person_id": person.id,
                    "name": person.name,
                    "total_sightings": sighting_row["cnt"],
                    "total_duration_s": round(sighting_row["total_dur"], 2),
                    "avg_confidence": round(sighting_row["avg_conf"], 4),
                    "first_seen": person.first_seen.isoformat() if person.first_seen else None,
                    "last_seen": person.last_seen.isoformat() if person.last_seen else None,
                    "embedding_count": emb_count,
                }
            except sqlite3.Error:
                logger.exception("Database error in get_person_stats for person_id=%d", person_id)
                raise

    # ─────────────────────────────────────────────────────────── memories

    def save_memory(
        self,
        content: str,
        memory_type: str = "conversation",
        importance: float = 0.5,
        person_id: Optional[int] = None,
        embedding: Optional[np.ndarray] = None,
    ) -> int:
        """Store a memory record with its embedding.

        Parameters
        ----------
        content : str
            Text content of the memory.
        memory_type : str
            Category (``"conversation"``, ``"observation"``, ``"fact"``,
            ``"preference"``).
        importance : float
            Importance score 0.0--1.0.
        person_id : int, optional
            Associated person, if any.
        embedding : np.ndarray, optional
            Pre-computed (1536,) float32 embedding vector.

        Returns
        -------
        int
            The new ``memories.id``.
        """
        with self._lock:
            try:
                blob = embedding.astype(EMBEDDING_DTYPE).tobytes() if embedding is not None else None
                with self._conn:
                    cur = self._conn.execute(
                        """
                        INSERT INTO memories (content, memory_type, importance, person_id, embedding)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (content, memory_type, importance, person_id, blob),
                    )
                logger.debug("Saved memory id=%d  type=%s", cur.lastrowid, memory_type)
                return cur.lastrowid  # type: ignore[return-value]
            except sqlite3.Error:
                logger.exception("Database error in save_memory")
                raise

    def get_all_memory_embeddings(self) -> List[Tuple[int, str, np.ndarray]]:
        """Return all memory embeddings for building the in-memory matrix.

        Returns
        -------
        list of (id, content, embedding)
            *embedding* is a 1-D ``float32`` NumPy array.  Rows without
            an embedding are skipped.
        """
        with self._lock:
            try:
                rows = self._conn.execute(
                    """
                    SELECT id, content, embedding
                    FROM memories
                    WHERE embedding IS NOT NULL
                    ORDER BY created_at DESC
                    LIMIT 500
                    """
                ).fetchall()
                results: List[Tuple[int, str, np.ndarray]] = []
                for row in rows:
                    emb = np.frombuffer(row["embedding"], dtype=np.float32).copy()
                    results.append((row["id"], row["content"], emb))
                return results
            except sqlite3.Error:
                logger.exception("Database error in get_all_memory_embeddings")
                raise

    def get_recent_conversation_content(self, limit: int = 30) -> list[str]:
        """Return the most recent conversation memory content strings (no embeddings)."""
        with self._lock:
            try:
                rows = self._conn.execute(
                    """SELECT content FROM memories
                       WHERE memory_type = 'conversation'
                       ORDER BY created_at DESC LIMIT ?""",
                    (limit,),
                ).fetchall()
                return [r["content"] for r in reversed(rows)]
            except sqlite3.Error:
                logger.exception("Database error in get_recent_conversation_content")
                return []

    def get_memories_for_person(
        self, person_id: int, limit: int = 20
    ) -> List[MemoryRecord]:
        """Fetch the most recent memories associated with a person.

        Parameters
        ----------
        person_id : int
            The person to look up.
        limit : int
            Maximum rows to return.

        Returns
        -------
        list[MemoryRecord]
        """
        with self._lock:
            try:
                rows = self._conn.execute(
                    """
                    SELECT id, content, memory_type, importance, person_id, created_at
                    FROM memories
                    WHERE person_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (person_id, limit),
                ).fetchall()
                return [self._row_to_memory(r) for r in rows]
            except sqlite3.Error:
                logger.exception(
                    "Database error in get_memories_for_person for person_id=%d",
                    person_id,
                )
                raise

    # ────────────────────────────────────────────────────────────── facts

    def save_fact(
        self,
        subject: str,
        predicate: str,
        object_val: str,
        confidence: float = 0.8,
        source_memory_id: Optional[int] = None,
        person_id: Optional[int] = None,
    ) -> int:
        """Store a structured fact record.

        Parameters
        ----------
        subject : str
            Entity the fact is about.
        predicate : str
            Relationship or attribute.
        object_val : str
            Value or related entity.
        confidence : float
            Confidence score 0.0--1.0.
        source_memory_id : int, optional
            Memory that produced this fact.
        person_id : int, optional
            Associated person, if any.

        Returns
        -------
        int
            The new ``facts.id``.
        """
        with self._lock:
            try:
                with self._conn:
                    cur = self._conn.execute(
                        """
                        INSERT INTO facts
                            (subject, predicate, object_val, confidence,
                             source_memory_id, person_id)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (subject, predicate, object_val, confidence,
                         source_memory_id, person_id),
                    )
                logger.debug(
                    "Saved fact id=%d  %s %s %s",
                    cur.lastrowid, subject, predicate, object_val,
                )
                return cur.lastrowid  # type: ignore[return-value]
            except sqlite3.Error:
                logger.exception("Database error in save_fact")
                raise

    def get_facts_for_person(self, person_id: int) -> List[FactRecord]:
        """Fetch all facts associated with a person.

        Parameters
        ----------
        person_id : int
            The person to look up.

        Returns
        -------
        list[FactRecord]
        """
        with self._lock:
            try:
                rows = self._conn.execute(
                    """
                    SELECT id, subject, predicate, object_val, confidence,
                           source_memory_id, person_id
                    FROM facts
                    WHERE person_id = ?
                    ORDER BY created_at DESC
                    """,
                    (person_id,),
                ).fetchall()
                return [self._row_to_fact(r) for r in rows]
            except sqlite3.Error:
                logger.exception(
                    "Database error in get_facts_for_person for person_id=%d",
                    person_id,
                )
                raise

    def get_all_facts(self, limit: int = 100) -> List[FactRecord]:
        """Fetch the most recent facts across all persons.

        Parameters
        ----------
        limit : int
            Maximum rows to return.

        Returns
        -------
        list[FactRecord]
        """
        with self._lock:
            try:
                rows = self._conn.execute(
                    """
                    SELECT id, subject, predicate, object_val, confidence,
                           source_memory_id, person_id
                    FROM facts
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [self._row_to_fact(r) for r in rows]
            except sqlite3.Error:
                logger.exception("Database error in get_all_facts")
                raise

    # ─────────────────────────────────────────────────────────── sessions

    def save_session(self, start_time: datetime) -> int:
        """Create a new session record.

        Parameters
        ----------
        start_time : datetime
            Session start timestamp.

        Returns
        -------
        int
            The new ``sessions.id``.
        """
        with self._lock:
            try:
                ts = (start_time.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
                      if isinstance(start_time, datetime) else str(start_time))
                with self._conn:
                    cur = self._conn.execute(
                        "INSERT INTO sessions (start_time) VALUES (?)",
                        (ts,),
                    )
                logger.debug("Created session id=%d", cur.lastrowid)
                return cur.lastrowid  # type: ignore[return-value]
            except sqlite3.Error:
                logger.exception("Database error in save_session")
                raise

    def update_session(
        self,
        session_id: int,
        end_time: datetime,
        summary: str,
    ) -> None:
        """Update a session with its end time and summary.

        Parameters
        ----------
        session_id : int
            Session to update.
        end_time : datetime
            When the session ended.
        summary : str
            GPT-generated session summary.
        """
        with self._lock:
            try:
                ts = (end_time.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
                      if isinstance(end_time, datetime) else str(end_time))
                with self._conn:
                    self._conn.execute(
                        """
                        UPDATE sessions
                        SET end_time = ?, summary = ?
                        WHERE id = ?
                        """,
                        (ts, summary, session_id),
                    )
                logger.debug("Updated session id=%d", session_id)
            except sqlite3.Error:
                logger.exception(
                    "Database error in update_session for session_id=%d",
                    session_id,
                )
                raise

    def get_recent_sessions(self, limit: int = 5) -> List[SessionRecord]:
        """Fetch the most recent session records.

        Parameters
        ----------
        limit : int
            Maximum rows to return.

        Returns
        -------
        list[SessionRecord]
        """
        with self._lock:
            try:
                rows = self._conn.execute(
                    """
                    SELECT id, start_time, end_time, summary
                    FROM sessions
                    ORDER BY start_time DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [self._row_to_session(r) for r in rows]
            except sqlite3.Error:
                logger.exception("Database error in get_recent_sessions")
                raise

    # -------------------------------------------------------- internal helpers

    @staticmethod
    def _row_to_person(row: sqlite3.Row) -> PersonRecord:
        """Convert a database row to a :class:`PersonRecord`."""
        return PersonRecord(
            id=row["id"],
            name=row["name"],
            notes=row["notes"],
            first_seen=_parse_dt(row["first_seen"]),
            last_seen=_parse_dt(row["last_seen"]),
            times_seen=row["times_seen"],
        )

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> MemoryRecord:
        """Convert a database row to a :class:`MemoryRecord`."""
        return MemoryRecord(
            id=row["id"],
            content=row["content"],
            memory_type=row["memory_type"],
            importance=row["importance"],
            person_id=row["person_id"],
            timestamp=_parse_dt(row["created_at"]) or datetime.now(timezone.utc),
        )

    @staticmethod
    def _row_to_fact(row: sqlite3.Row) -> FactRecord:
        """Convert a database row to a :class:`FactRecord`."""
        return FactRecord(
            id=row["id"],
            subject=row["subject"],
            predicate=row["predicate"],
            object_val=row["object_val"],
            confidence=row["confidence"],
            source_memory_id=row["source_memory_id"],
            person_id=row["person_id"],
        )

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> SessionRecord:
        """Convert a database row to a :class:`SessionRecord`."""
        return SessionRecord(
            id=row["id"],
            start_time=_parse_dt(row["start_time"]) or datetime.now(timezone.utc),
            end_time=_parse_dt(row["end_time"]),
            summary=row["summary"] or "",
        )

    # --------------------------------------------------------------- cleanup

    def close(self) -> None:
        """Close the underlying database connection."""
        with self._lock:
            self._conn.close()
            logger.info("FaceRepository closed  db=%s", self._db_path)

    def __del__(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
