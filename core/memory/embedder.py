"""Text embedding via OpenAI for semantic memory search.

Wraps the OpenAI embeddings API to produce L2-normalised float32 vectors
that can be compared with cosine similarity (dot product).

Usage::

    from config import OPENAI_API_KEY, EMBEDDING_MODEL
    from core.memory.embedder import TextEmbedder

    embedder = TextEmbedder(api_key=OPENAI_API_KEY, model=EMBEDDING_MODEL)
    vec = embedder.embed("Alice likes coffee")
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np
import openai

logger = logging.getLogger(__name__)


class TextEmbedder:
    """Embeds text using OpenAI text-embedding-3-small (1536-dim).

    Parameters
    ----------
    api_key : str
        OpenAI API key.
    model : str
        Embedding model name (e.g. ``"text-embedding-3-small"``).
    """

    EMBEDDING_DIM = 1536

    def __init__(self, api_key: str, model: str) -> None:
        from config import EMBEDDING_TIMEOUT_S
        self._client = openai.OpenAI(api_key=api_key, timeout=EMBEDDING_TIMEOUT_S)
        self._model = model

    def embed(self, text: str) -> np.ndarray:
        """Return a (1536,) float32 L2-normalised embedding for *text*.

        Parameters
        ----------
        text : str
            The text to embed.  Empty or whitespace-only strings return a
            zero vector.

        Returns
        -------
        np.ndarray
            1-D float32 array of length :pyattr:`EMBEDDING_DIM`.

        Raises
        ------
        openai.OpenAIError
            On API failures after logging the error.
        """
        text = text.strip()
        if not text:
            logger.warning("embed() called with empty text, returning zero vector")
            return np.zeros(self.EMBEDDING_DIM, dtype=np.float32)

        try:
            response = self._client.embeddings.create(
                input=text,
                model=self._model,
            )
            vec = np.array(response.data[0].embedding, dtype=np.float32)
            # L2-normalise for cosine similarity via dot product.
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            return vec
        except openai.OpenAIError:
            logger.exception("OpenAI embedding request failed for text=%r", text[:80])
            raise

    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Batch embedding for efficiency.

        Parameters
        ----------
        texts : list[str]
            Texts to embed.  Empty strings produce zero vectors.

        Returns
        -------
        list[np.ndarray]
            One (1536,) float32 L2-normalised vector per input text.
        """
        if not texts:
            return []

        # Filter out empty strings but remember their positions.
        non_empty_indices: List[int] = []
        non_empty_texts: List[str] = []
        for i, t in enumerate(texts):
            stripped = t.strip()
            if stripped:
                non_empty_indices.append(i)
                non_empty_texts.append(stripped)

        # Pre-fill results with zero vectors.
        results: List[np.ndarray] = [
            np.zeros(self.EMBEDDING_DIM, dtype=np.float32) for _ in texts
        ]

        if not non_empty_texts:
            return results

        try:
            response = self._client.embeddings.create(
                input=non_empty_texts,
                model=self._model,
            )
            for item, idx in zip(response.data, non_empty_indices):
                vec = np.array(item.embedding, dtype=np.float32)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                results[idx] = vec
        except openai.OpenAIError:
            logger.exception("OpenAI batch embedding request failed")
            raise

        return results
