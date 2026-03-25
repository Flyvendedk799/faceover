"""CLIP-based object recognition for refined identification.

Uses OpenCLIP ViT-B-32 to identify objects by comparing image crops against
text descriptions and a gallery of saved embeddings.  The CLIP model is loaded
lazily on first use to avoid slowing down application startup.

Architecture mirrors face recognition:
  - YOLO detects WHERE objects are (bounding boxes)
  - CLIP identifies WHAT objects are (embeddings vs text/gallery)
"""

import logging
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Embedding dimension for ViT-B-32.
CLIP_EMBEDDING_DIM = 512


class CLIPRecognizer:
    """Identifies objects using CLIP image-text similarity.

    Lazy-loads the CLIP model on first use.  Thread-safe via double-checked
    locking (same pattern as ObjectDetector).

    Parameters
    ----------
    repository : FaceRepository, optional
        Database for loading/saving gallery embeddings.
    similarity_threshold : float
        Minimum cosine similarity to consider a gallery match valid.
    """

    def __init__(
        self,
        repository=None,
        similarity_threshold: float = 0.25,
    ) -> None:
        self._repo = repository
        self._similarity_threshold = similarity_threshold

        # Model state (lazy-loaded).
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._init_lock = threading.Lock()
        self._init_failed = False

        # Gallery: label -> list of embeddings (loaded from DB).
        self._gallery: Dict[str, List[np.ndarray]] = {}
        self._gallery_loaded = False

        # Text embedding cache: text -> embedding.
        self._text_cache: Dict[str, np.ndarray] = {}

    # ── Lazy model loading ─────────────────────────────────────────

    def _ensure_model(self) -> bool:
        """Load the CLIP model if not already loaded. Returns True on success."""
        if self._init_failed:
            return False
        if self._model is not None:
            return True

        with self._init_lock:
            if self._model is not None:
                return True
            if self._init_failed:
                return False

            try:
                import open_clip
                import torch

                logger.info("Loading CLIP model ViT-B-32 (laion2b_s34b_b79k)...")
                model, _, preprocess = open_clip.create_model_and_transforms(
                    "ViT-B-32",
                    pretrained="laion2b_s34b_b79k",
                )
                model.eval()

                # Use CPU for inference (lightweight, no GPU needed).
                self._device = "cpu"
                self._model = model.to(self._device)
                self._preprocess = preprocess
                self._tokenizer = open_clip.get_tokenizer("ViT-B-32")

                logger.info("CLIP model ready (device=%s)", self._device)
                return True
            except Exception:
                self._init_failed = True
                logger.exception("Failed to load CLIP model")
                return False

    def _ensure_gallery(self) -> None:
        """Load gallery embeddings from the database (once)."""
        if self._gallery_loaded:
            return
        self._gallery_loaded = True

        if self._repo is None:
            return

        try:
            rows = self._repo.get_all_object_gallery()
            for label, embedding in rows:
                if label not in self._gallery:
                    self._gallery[label] = []
                self._gallery[label].append(embedding)
            logger.info(
                "CLIP gallery loaded: %d labels, %d embeddings",
                len(self._gallery),
                sum(len(v) for v in self._gallery.values()),
            )
        except Exception:
            logger.debug("Failed to load CLIP gallery", exc_info=True)

    # ── Public API ─────────────────────────────────────────────────

    def get_embedding(self, crop: np.ndarray) -> Optional[np.ndarray]:
        """Compute the CLIP image embedding for a BGR crop.

        Parameters
        ----------
        crop : np.ndarray
            HxWx3 uint8 BGR image (OpenCV convention).

        Returns
        -------
        np.ndarray or None
            Normalised 512-dim float32 embedding, or None on failure.
        """
        if not self._ensure_model():
            return None

        try:
            import torch
            from PIL import Image

            # Convert BGR (OpenCV) to RGB (PIL).
            rgb = crop[:, :, ::-1]
            pil_image = Image.fromarray(rgb)

            # Preprocess and encode.
            image_tensor = self._preprocess(pil_image).unsqueeze(0).to(self._device)

            with torch.no_grad():
                features = self._model.encode_image(image_tensor)
                features = features / features.norm(dim=-1, keepdim=True)

            embedding = features.cpu().numpy().astype(np.float32).flatten()
            return embedding
        except Exception:
            logger.debug("CLIP get_embedding failed", exc_info=True)
            return None

    def _get_text_embeddings(self, texts: List[str]) -> Optional[np.ndarray]:
        """Compute CLIP text embeddings (with caching).

        Returns
        -------
        np.ndarray or None
            Shape (len(texts), 512) float32 matrix, or None on failure.
        """
        if not self._ensure_model():
            return None

        # Check cache for all texts.
        uncached = [t for t in texts if t not in self._text_cache]

        if uncached:
            try:
                import torch

                tokens = self._tokenizer(uncached).to(self._device)
                with torch.no_grad():
                    features = self._model.encode_text(tokens)
                    features = features / features.norm(dim=-1, keepdim=True)

                embeddings = features.cpu().numpy().astype(np.float32)
                for i, text in enumerate(uncached):
                    self._text_cache[text] = embeddings[i]
            except Exception:
                logger.debug("CLIP text encoding failed", exc_info=True)
                return None

        # Assemble result from cache.
        result = np.stack([self._text_cache[t] for t in texts])
        return result

    def identify(
        self,
        crop: np.ndarray,
        candidates: Optional[List[str]] = None,
    ) -> Tuple[str, float]:
        """Identify an object crop using CLIP.

        Compares the image embedding against:
          1. Text embeddings of candidate labels (if provided).
          2. Saved gallery embeddings.

        Parameters
        ----------
        crop : np.ndarray
            HxWx3 uint8 BGR image crop of the detected object.
        candidates : list of str, optional
            Text labels to compare against (e.g. YOLO class names or
            user-provided hints).

        Returns
        -------
        (label, confidence) : tuple[str, float]
            The best matching label and its cosine similarity score.
            Returns ("unknown", 0.0) if no match exceeds the threshold.
        """
        image_emb = self.get_embedding(crop)
        if image_emb is None:
            return ("unknown", 0.0)

        self._ensure_gallery()

        best_label = "unknown"
        best_score = 0.0

        # 1. Compare against gallery embeddings.
        for label, embeddings in self._gallery.items():
            for gallery_emb in embeddings:
                sim = float(np.dot(image_emb, gallery_emb))
                if sim > best_score:
                    best_score = sim
                    best_label = label

        # 2. Compare against text candidates.
        if candidates:
            text_embs = self._get_text_embeddings(
                [f"a photo of a {c}" for c in candidates]
            )
            if text_embs is not None:
                similarities = text_embs @ image_emb
                idx = int(np.argmax(similarities))
                text_score = float(similarities[idx])
                if text_score > best_score:
                    best_score = text_score
                    best_label = candidates[idx]

        if best_score < self._similarity_threshold:
            return ("unknown", best_score)

        return (best_label, best_score)

    def save_to_gallery(self, label: str, embedding: np.ndarray) -> None:
        """Persist a CLIP embedding to the gallery.

        Parameters
        ----------
        label : str
            The object name/label.
        embedding : np.ndarray
            512-dim float32 CLIP image embedding.
        """
        # Update in-memory gallery.
        if label not in self._gallery:
            self._gallery[label] = []
        self._gallery[label].append(embedding)

        # Persist to DB.
        if self._repo is not None:
            try:
                self._repo.save_object_gallery(label, embedding)
            except Exception:
                logger.debug("Failed to save CLIP embedding to DB", exc_info=True)

        logger.info("CLIP gallery: saved embedding for '%s' (total=%d)",
                     label, len(self._gallery[label]))

    def gallery_labels(self) -> List[str]:
        """Return all labels currently in the gallery."""
        self._ensure_gallery()
        return list(self._gallery.keys())

    @property
    def is_available(self) -> bool:
        """Check if the CLIP model can be loaded (without actually loading)."""
        if self._model is not None:
            return True
        if self._init_failed:
            return False
        try:
            import open_clip  # noqa: F401
            return True
        except ImportError:
            return False
