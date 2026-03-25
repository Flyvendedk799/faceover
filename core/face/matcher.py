"""Face embedding matching against a known-person gallery.

Stores embeddings in a contiguous numpy matrix for fast batch cosine
similarity via a single matrix-vector dot product.

Features:
  - **Quality-weighted matching**: embeddings are weighted by their
    quality score so high-quality frontal shots dominate over blurry ones.
  - **Per-person aggregation**: when multiple embeddings exist for the
    same person, the best-scoring one determines the match.
  - **Pre-allocated matrix**: avoids O(N²) vstack cost by padding.
"""

import logging
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import FACE_MATCH_THRESHOLD

logger = logging.getLogger(__name__)

# Pre-allocate embedding matrix with this many extra rows to avoid
# frequent vstack operations.
_PREALLOC_PADDING = 64


@dataclass(frozen=True)
class MatchResult:
    """Successful match against a known person."""

    person_id: int
    person_name: str
    score: float


class FaceMatcher:
    """Gallery of known-person embeddings with fast cosine-similarity lookup.

    All public methods are thread-safe.  Embeddings **must** be
    L2-normalised (unit vectors) so that cosine similarity reduces to
    a dot product.
    """

    EMBEDDING_DIM = 512

    def __init__(self, threshold: float = FACE_MATCH_THRESHOLD) -> None:
        self._threshold = threshold
        self._lock = threading.Lock()

        # Core storage — pre-allocated with padding.
        self._embeddings: Optional[np.ndarray] = None  # (capacity, 512) float32
        self._qualities: Optional[np.ndarray] = None   # (capacity,) float32
        self._person_ids: list[int] = []
        self._person_names: list[str] = []
        self._count = 0  # number of filled rows in the matrix

        # Pending buffer to amortise flush cost.
        self._pending: list[tuple[int, str, np.ndarray, float]] = []

    # ── gallery management ────────────────────────────────────────

    @property
    def size(self) -> int:
        """Number of embeddings in the gallery (including pending)."""
        with self._lock:
            return self._count + len(self._pending)

    def add_embedding(
        self,
        person_id: int,
        name: str,
        embedding: np.ndarray,
        quality: float = 0.5,
    ) -> None:
        """Add a single embedding for a person.

        Args:
            person_id: Unique database ID.
            name: Display name.
            embedding: L2-normalised (512,) float32 vector.
            quality: Detection confidence (0.0-1.0) used for weighting.
        """
        embedding = self._validate(embedding)
        quality = max(0.1, min(1.0, quality))  # clamp, never zero

        with self._lock:
            self._pending.append((person_id, name, embedding, quality))

        logger.debug(
            "Queued embedding for person %d ('%s') q=%.2f -- pending: %d",
            person_id, name, quality, len(self._pending),
        )

    def remove_person(self, person_id: int) -> int:
        """Remove all embeddings for *person_id*.  Returns count removed."""
        with self._lock:
            if self._pending:
                self._flush_pending()

            if self._count == 0:
                return 0

            keep_mask = np.array(
                [pid != person_id for pid in self._person_ids], dtype=bool
            )
            removed = int((~keep_mask).sum())

            if removed == 0:
                return 0

            # Compact arrays.
            kept_indices = np.where(keep_mask)[0]
            new_count = len(kept_indices)
            self._embeddings[:new_count] = self._embeddings[kept_indices]
            self._qualities[:new_count] = self._qualities[kept_indices]
            self._person_ids = [self._person_ids[i] for i in kept_indices]
            self._person_names = [self._person_names[i] for i in kept_indices]
            self._count = new_count

        logger.debug(
            "Removed %d embedding(s) for person %d -- gallery size: %d",
            removed, person_id, self.size,
        )
        return removed

    def clear(self) -> None:
        """Remove all embeddings from the gallery."""
        with self._lock:
            self._embeddings = None
            self._qualities = None
            self._person_ids.clear()
            self._person_names.clear()
            self._pending.clear()
            self._count = 0
        logger.info("Gallery cleared")

    # ── matching ──────────────────────────────────────────────────

    def find_match(
        self, embedding: np.ndarray, threshold: Optional[float] = None,
    ) -> Optional[MatchResult]:
        """Find the best matching person for an embedding.

        Uses quality-weighted cosine similarity and per-person
        aggregation: for each person, takes the best score across
        all their embeddings.

        Returns:
            A ``MatchResult`` if the best score exceeds the threshold.
        """
        embedding = self._validate(embedding)

        with self._lock:
            if self._pending:
                self._flush_pending()

            if self._count == 0:
                return None

            # Cosine similarity = dot product for unit vectors.
            active_emb = self._embeddings[:self._count]
            active_qual = self._qualities[:self._count]

            similarities = active_emb @ embedding  # (N,)

            # Quality weighting: boost scores from high-quality embeddings.
            # Use sqrt(quality) as weight so the effect is moderate.
            weighted = similarities * np.sqrt(active_qual)

            # Per-person aggregation: for each person, take the max score.
            person_best: dict[int, tuple[float, int]] = {}  # pid → (score, idx)
            for i in range(self._count):
                pid = self._person_ids[i]
                score = float(weighted[i])
                if pid not in person_best or score > person_best[pid][0]:
                    person_best[pid] = (score, i)

            if not person_best:
                return None

            best_pid = max(person_best, key=lambda p: person_best[p][0])
            best_score, best_idx = person_best[best_pid]

        effective_threshold = threshold if threshold is not None else self._threshold
        if best_score < effective_threshold:
            return None

        return MatchResult(
            person_id=self._person_ids[best_idx],
            person_name=self._person_names[best_idx],
            score=best_score,
        )

    # ── bulk loading ──────────────────────────────────────────────

    def load_from_db(self, repository) -> int:
        """Populate the gallery from the database at startup."""
        rows = repository.get_all_embeddings()
        if not rows:
            logger.info("No embeddings found in database")
            return 0

        ids: list[int] = []
        names: list[str] = []
        vectors: list[np.ndarray] = []

        for person_id, name, blob in rows:
            try:
                vec = np.frombuffer(blob, dtype=np.float32).copy()
                if vec.shape != (self.EMBEDDING_DIM,):
                    logger.warning(
                        "Skipping embedding for person %d: bad shape %s",
                        person_id, vec.shape,
                    )
                    continue
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                ids.append(person_id)
                names.append(name)
                vectors.append(vec)
            except Exception:
                logger.exception(
                    "Failed to decode embedding for person %d", person_id
                )

        if not vectors:
            return 0

        n = len(vectors)
        capacity = n + _PREALLOC_PADDING

        with self._lock:
            self._person_ids = ids
            self._person_names = names
            self._embeddings = np.zeros(
                (capacity, self.EMBEDDING_DIM), dtype=np.float32
            )
            self._embeddings[:n] = np.vstack(vectors)
            # Default quality 0.5 for DB-loaded embeddings (no quality stored).
            self._qualities = np.full(capacity, 0.5, dtype=np.float32)
            self._count = n

        logger.info("Loaded %d embeddings from database", n)
        return n

    # ── internal ──────────────────────────────────────────────────

    def _flush_pending(self) -> None:
        """Merge pending embeddings into the pre-allocated matrix.

        Must be called while holding ``_lock``.
        """
        if not self._pending:
            return

        needed = self._count + len(self._pending)

        # Grow the matrix if needed.
        if self._embeddings is None or needed > self._embeddings.shape[0]:
            new_cap = needed + _PREALLOC_PADDING
            new_emb = np.zeros((new_cap, self.EMBEDDING_DIM), dtype=np.float32)
            new_qual = np.full(new_cap, 0.5, dtype=np.float32)
            if self._embeddings is not None and self._count > 0:
                new_emb[:self._count] = self._embeddings[:self._count]
                new_qual[:self._count] = self._qualities[:self._count]
            self._embeddings = new_emb
            self._qualities = new_qual

        for pid, name, vec, quality in self._pending:
            self._embeddings[self._count] = vec
            self._qualities[self._count] = quality
            self._person_ids.append(pid)
            self._person_names.append(name)
            self._count += 1

        logger.debug(
            "Flushed %d pending embeddings -- gallery size: %d",
            len(self._pending), self._count,
        )
        self._pending.clear()

    def _validate(self, embedding: np.ndarray) -> np.ndarray:
        """Ensure the embedding is the right shape and dtype."""
        embedding = np.asarray(embedding, dtype=np.float32).flatten()
        if embedding.shape != (self.EMBEDDING_DIM,):
            raise ValueError(
                f"Expected ({self.EMBEDDING_DIM},) embedding, got {embedding.shape}"
            )
        return embedding
