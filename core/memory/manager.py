"""Memory orchestrator for FaceVoice cross-session memory.

Coordinates text embedding, semantic retrieval, fact extraction, and
session management.  Keeps an in-memory numpy matrix of all memory
embeddings for fast cosine-similarity recall (same pattern as
:class:`~core.face.matcher.FaceMatcher`).

Usage::

    from config import OPENAI_API_KEY, EMBEDDING_MODEL, MEMORY_TOP_K
    from core.db.repository import FaceRepository
    from core.memory import MemoryManager, TextEmbedder, FactExtractor

    repo = FaceRepository(DB_PATH)
    embedder = TextEmbedder(OPENAI_API_KEY, EMBEDDING_MODEL)
    extractor = FactExtractor(OPENAI_API_KEY)
    manager = MemoryManager(repo, embedder, extractor)
    manager.load_from_db()
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
import openai

from config import FACT_EXTRACTION_INTERVAL, MEMORY_RECALL_THRESHOLD, MEMORY_TOP_K
from core.db.repository import FaceRepository
from core.memory.embedder import TextEmbedder
from core.memory.extractor import FactExtractor
from core.types import FactRecord, MemoryRecord, SceneState, SessionRecord

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    """Return the current UTC time as a timezone-aware datetime."""
    return datetime.now(timezone.utc)


_PREALLOC_PAD = 64


class MemoryManager:
    """Orchestrates cross-session memory: embedding, recall, facts, sessions.

    Parameters
    ----------
    repository : FaceRepository
        Database access layer.
    embedder : TextEmbedder
        Text embedding service.
    extractor : FactExtractor
        Fact extraction service.
    """

    def __init__(
        self,
        repository: FaceRepository,
        embedder: TextEmbedder,
        extractor: FactExtractor,
    ) -> None:
        self._repo = repository
        self._embedder = embedder
        self._extractor = extractor
        self._lock = threading.Lock()

        # In-memory embedding matrix with pre-allocated padding.
        self._memory_matrix: Optional[np.ndarray] = None  # (capacity, 1536)
        self._memory_ids: List[int] = []
        self._memory_contents: List[str] = []
        self._memory_count: int = 0  # filled rows in matrix

        # Conversation buffer for periodic fact extraction.
        self._conversation_buffer: List[str] = []
        self._turn_count: int = 0

        # Current session tracking.
        self._current_session: Optional[SessionRecord] = None

    # ── bulk loading ──────────────────────────────────────────────

    def load_from_db(self) -> int:
        """Load all memory embeddings into the numpy matrix.

        Follows the same bulk-load pattern as
        :meth:`FaceMatcher.load_from_db`: fetch all rows, validate shapes,
        L2-normalise, and ``vstack`` into a contiguous matrix.

        Returns
        -------
        int
            Number of memory embeddings loaded.
        """
        rows = self._repo.get_all_memory_embeddings()
        if not rows:
            logger.info("No memory embeddings found in database")
            return 0

        ids: List[int] = []
        contents: List[str] = []
        vectors: List[np.ndarray] = []

        for mem_id, content, embedding in rows:
            try:
                if embedding.shape != (TextEmbedder.EMBEDDING_DIM,):
                    logger.warning(
                        "Skipping memory %d: bad embedding shape %s",
                        mem_id,
                        embedding.shape,
                    )
                    continue
                # Re-normalise for safety.
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm
                ids.append(mem_id)
                contents.append(content)
                vectors.append(embedding)
            except Exception:
                logger.exception("Failed to process memory embedding id=%d", mem_id)

        if not vectors:
            return 0

        n = len(vectors)
        capacity = n + _PREALLOC_PAD

        with self._lock:
            self._memory_ids = ids
            self._memory_contents = contents
            self._memory_matrix = np.zeros(
                (capacity, TextEmbedder.EMBEDDING_DIM), dtype=np.float32
            )
            self._memory_matrix[:n] = np.vstack(vectors)
            self._memory_count = n

        logger.info("Loaded %d memory embeddings from database", n)
        return n

    # ── save ──────────────────────────────────────────────────────

    def save_memory(
        self,
        content: str,
        memory_type: str = "observation",
        importance: float = 0.5,
        person_id: Optional[int] = None,
    ) -> int:
        """Embed text, store in DB, and add to the in-memory matrix.

        Parameters
        ----------
        content : str
            The text to memorise.
        memory_type : str
            Category: ``"conversation"``, ``"observation"``, ``"fact"``,
            ``"preference"``.
        importance : float
            Importance score 0.0--1.0.
        person_id : int, optional
            Associated person, if any.

        Returns
        -------
        int
            The new ``memories.id``.
        """
        content = content.strip()
        if not content:
            raise ValueError("Cannot save empty memory content")

        embedding = self._embedder.embed(content)
        mem_id = self._repo.save_memory(
            content=content,
            memory_type=memory_type,
            importance=importance,
            person_id=person_id,
            embedding=embedding,
        )

        # Append to pre-allocated in-memory matrix.
        with self._lock:
            dim = TextEmbedder.EMBEDDING_DIM
            if self._memory_matrix is None:
                capacity = 1 + _PREALLOC_PAD
                self._memory_matrix = np.zeros((capacity, dim), dtype=np.float32)
                self._memory_count = 0

            # Grow if needed.
            if self._memory_count >= self._memory_matrix.shape[0]:
                new_cap = self._memory_count + _PREALLOC_PAD
                new_mat = np.zeros((new_cap, dim), dtype=np.float32)
                new_mat[:self._memory_count] = self._memory_matrix[:self._memory_count]
                self._memory_matrix = new_mat

            self._memory_matrix[self._memory_count] = embedding
            self._memory_count += 1
            self._memory_ids.append(mem_id)
            self._memory_contents.append(content)

        logger.debug(
            "Saved memory id=%d  type=%s  importance=%.2f",
            mem_id,
            memory_type,
            importance,
        )
        return mem_id

    # ── recall ────────────────────────────────────────────────────

    def recall(
        self,
        query: str,
        top_k: int = MEMORY_TOP_K,
        person_id: Optional[int] = None,
    ) -> List[MemoryRecord]:
        """Semantic search over all stored memories.

        Embeds the query, computes cosine similarity against the in-memory
        matrix (dot product on L2-normalised vectors), and returns the
        top-k results.

        Parameters
        ----------
        query : str
            Natural language query.
        top_k : int
            Maximum results to return.
        person_id : int, optional
            If given, also fetch person-specific memories from the DB and
            merge with semantic results.

        Returns
        -------
        list[MemoryRecord]
            Ranked by relevance (highest similarity first).
        """
        query = query.strip()
        if not query:
            return []

        results: List[MemoryRecord] = []

        with self._lock:
            if self._memory_matrix is not None and self._memory_count > 0:
                query_vec = self._embedder.embed(query)
                # Cosine similarity = dot product for L2-normalised vectors.
                active = self._memory_matrix[:self._memory_count]
                similarities = active @ query_vec  # (N,)

                # Get top-k indices.
                k = min(top_k, len(self._memory_ids))
                top_indices = np.argsort(similarities)[::-1][:k]

                for idx in top_indices:
                    score = float(similarities[idx])
                    if score < MEMORY_RECALL_THRESHOLD:
                        break  # Irrelevant below threshold.
                    results.append(
                        MemoryRecord(
                            id=self._memory_ids[idx],
                            content=self._memory_contents[idx],
                            importance=score,  # Use similarity as importance.
                        )
                    )

        # Merge person-specific memories if requested.
        if person_id is not None:
            seen_ids = {m.id for m in results}
            person_memories = self._repo.get_memories_for_person(person_id)
            for pm in person_memories:
                if pm.id not in seen_ids:
                    results.append(pm)

        return results[:top_k]

    # ── context building ──────────────────────────────────────────

    def get_context_memories(self, scene_state: SceneState) -> str:
        """Build a memory context string for the AI prompt.

        Gathers person-specific memories for visible known faces, recent
        session summaries, and relevant facts into a single formatted
        string suitable for prompt injection.

        Parameters
        ----------
        scene_state : SceneState
            Current scene with tracked faces.

        Returns
        -------
        str
            Formatted memory context, or empty string if nothing relevant.
        """
        sections: List[str] = []

        # Person-specific memories for known visible faces.
        for face in scene_state.known_faces:
            if face.person_id is None:
                continue

            person_memories = self._repo.get_memories_for_person(
                face.person_id, limit=5
            )
            person_facts = self._repo.get_facts_for_person(face.person_id)

            if person_memories or person_facts:
                lines: List[str] = [f"About {face.person_name}:"]
                for mem in person_memories:
                    lines.append(f"  - {mem.content}")
                for fact in person_facts:
                    lines.append(
                        f"  - {fact.subject} {fact.predicate} {fact.object_val}"
                    )
                sections.append("\n".join(lines))

        # Recent session summaries.
        recent_sessions = self._repo.get_recent_sessions(limit=3)
        if recent_sessions:
            session_lines = ["Recent session summaries:"]
            for sess in recent_sessions:
                if sess.summary:
                    ts = sess.start_time.strftime("%Y-%m-%d %H:%M")
                    session_lines.append(f"  - [{ts}] {sess.summary}")
            if len(session_lines) > 1:
                sections.append("\n".join(session_lines))

        # General facts.
        all_facts = self._repo.get_all_facts(limit=20)
        if all_facts:
            # Exclude facts already shown per-person above.
            shown_person_ids = {
                f.person_id for f in scene_state.known_faces if f.person_id
            }
            general_facts = [
                f for f in all_facts if f.person_id not in shown_person_ids
            ]
            if general_facts:
                fact_lines = ["Known facts:"]
                for fact in general_facts:
                    fact_lines.append(
                        f"  - {fact.subject} {fact.predicate} {fact.object_val}"
                    )
                sections.append("\n".join(fact_lines))

        if not sections:
            return ""

        return "=== Memory Context ===\n" + "\n\n".join(sections)

    # ── conversation tracking ─────────────────────────────────────

    def log_conversation_turn(self, role: str, content: str) -> None:
        """Log a conversation turn and periodically trigger fact extraction.

        Every :data:`FACT_EXTRACTION_INTERVAL` turns, the accumulated
        buffer is sent to the :class:`FactExtractor` and results are
        stored in the DB.

        Parameters
        ----------
        role : str
            ``"user"`` or ``"assistant"``.
        content : str
            Message content.
        """
        content = content.strip()
        if not content:
            return

        self._conversation_buffer.append(f"{role}: {content}")
        self._turn_count += 1

        # Save conversation as a memory.
        try:
            self.save_memory(
                content=f"{role}: {content}",
                memory_type="conversation",
                importance=0.3,
            )
        except Exception:
            logger.exception("Failed to save conversation turn as memory")

        # Periodic fact extraction.
        if self._turn_count % FACT_EXTRACTION_INTERVAL == 0:
            self._extract_and_store_facts()

    def _extract_and_store_facts(self) -> None:
        """Run fact extraction on the conversation buffer and persist results."""
        if not self._conversation_buffer:
            return

        transcript = "\n".join(self._conversation_buffer)

        try:
            facts = self._extractor.extract(transcript)
            for fact in facts:
                person = self._repo.lookup_by_name(fact.subject)
                person_id = person.id if person else None

                self._repo.save_fact(
                    subject=fact.subject,
                    predicate=fact.predicate,
                    object_val=fact.object_val,
                    confidence=fact.confidence,
                    source_memory_id=None,
                    person_id=person_id,
                )
            logger.info("Extracted and stored %d facts", len(facts))
        except Exception:
            logger.exception("Fact extraction failed")
        finally:
            # Always clear the buffer — even on error — to prevent
            # re-processing the same conversation data.
            self._conversation_buffer.clear()

    # ── session management ────────────────────────────────────────

    def start_session(self) -> SessionRecord:
        """Create a new session record in the database.

        Returns
        -------
        SessionRecord
            The newly created session.
        """
        now = _utcnow()
        session_id = self._repo.save_session(start_time=now)

        self._current_session = SessionRecord(
            id=session_id,
            start_time=now,
        )
        self._conversation_buffer.clear()
        self._turn_count = 0

        logger.info("Started session id=%d", session_id)
        return self._current_session

    def end_session(self) -> None:
        """End the current session, generating a summary via GPT-4o-mini.

        Any remaining conversation turns in the buffer are used for a
        final fact extraction pass before summary generation.
        """
        if self._current_session is None or self._current_session.id is None:
            logger.warning("end_session called with no active session")
            return

        # Final fact extraction from remaining buffer.
        if self._conversation_buffer:
            self._extract_and_store_facts()

        # Generate session summary.
        summary = self._generate_session_summary()
        now = _utcnow()

        self._repo.update_session(
            session_id=self._current_session.id,
            end_time=now,
            summary=summary,
        )

        # Save summary as a memory for future recall.
        if summary:
            try:
                self.save_memory(
                    content=f"Session summary: {summary}",
                    memory_type="observation",
                    importance=0.7,
                )
            except Exception:
                logger.exception("Failed to save session summary as memory")

        logger.info(
            "Ended session id=%d  summary=%r",
            self._current_session.id,
            summary[:80] if summary else "",
        )
        self._current_session = None

    def _generate_session_summary(self) -> str:
        """Use GPT-4o-mini to produce a short session summary.

        Falls back to an empty string if the API call fails.
        """
        # Get recent conversation content without loading embeddings.
        recent_content = self._repo.get_recent_conversation_content(limit=30)
        if not recent_content:
            return ""

        transcript = "\n".join(recent_content)

        try:
            client = self._embedder._client.with_options(max_retries=0, timeout=5.0)
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Summarise the following conversation session in "
                            "1-2 sentences. Focus on key topics discussed, "
                            "people mentioned, and any decisions or facts "
                            "established. Be concise."
                        ),
                    },
                    {"role": "user", "content": transcript},
                ],
                temperature=0.3,
                max_tokens=150,
            )
            summary = (response.choices[0].message.content or "").strip()
            return summary
        except openai.RateLimitError:
            logger.warning("Skipping session summary generation because OpenAI quota is exhausted")
            return ""
        except openai.OpenAIError:
            logger.exception("Session summary generation failed")
            return ""
