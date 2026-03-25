"""GPT-4o Vision scene analysis (on-demand, rate-limited).

Encodes a camera frame as JPEG, sends it to the OpenAI Vision API, and
returns a concise textual description.  Rate-limited so that it never
exceeds one call per ``VISION_RATE_LIMIT_S`` seconds.
"""

import asyncio
import base64
import logging
import time
from typing import Optional

import cv2
import numpy as np

from config import (
    OPENAI_API_KEY,
    VISION_MAX_TOKENS,
    VISION_MODEL,
    VISION_RATE_LIMIT_S,
)
from core.errors import VisionError

logger = logging.getLogger(__name__)

_DEFAULT_PROMPT = "Describe what you see in this image briefly and factually."


class SceneAnalyzer:
    """Analyzes camera frames using GPT-4o Vision.  Rate-limited, on-demand only.

    The synchronous OpenAI call is dispatched via ``asyncio.to_thread``
    so it never blocks the event loop.  Results are cached so that
    callers that poll faster than the rate limit get the most recent
    description instead of an error.
    """

    def __init__(
        self,
        api_key: str = OPENAI_API_KEY,
        model: str = VISION_MODEL,
        rate_limit_s: float = VISION_RATE_LIMIT_S,
        max_tokens: int = VISION_MAX_TOKENS,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._rate_limit_s = rate_limit_s
        self._max_tokens = max_tokens
        self._client: Optional[object] = None  # openai.OpenAI
        self._last_call: float = 0.0  # monotonic timestamp
        self._cached_result: Optional[str] = None
        self._quota_exhausted: bool = False

    # ── public API ────────────────────────────────────────────────

    async def analyze(self, frame: np.ndarray, question: str = "") -> str:
        """Encode *frame* as JPEG base64 and send to GPT-4o Vision.

        Args:
            frame: HxWx3 uint8 BGR image (OpenCV convention).
            question: Optional custom prompt.  Falls back to a generic
                "describe what you see" prompt when empty.

        Returns:
            The model's textual description of the scene.  If called
            more frequently than :pydata:`VISION_RATE_LIMIT_S`, the
            most recently cached result is returned instead.

        Raises:
            VisionError: If encoding or the API call fails.
        """
        if frame is None or frame.size == 0:
            return self._cached_result or ""

        if self._quota_exhausted:
            raise VisionError("OpenAI quota exhausted — skipping Vision call")

        # ── rate limit ────────────────────────────────────────────
        now = time.monotonic()
        if now - self._last_call < self._rate_limit_s:
            logger.debug(
                "Vision rate-limited (%.1fs remaining)",
                self._rate_limit_s - (now - self._last_call),
            )
            return self._cached_result or ""

        # ── encode frame ──────────────────────────────────────────
        try:
            ok, buf = cv2.imencode(
                ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75]
            )
            if not ok:
                raise VisionError("cv2.imencode failed to encode frame as JPEG")
            b64_image = base64.b64encode(buf.tobytes()).decode("utf-8")
        except VisionError:
            raise
        except Exception as exc:
            raise VisionError(f"Frame encoding failed: {exc}") from exc

        # ── call GPT-4o Vision ────────────────────────────────────
        prompt = question.strip() if question.strip() else _DEFAULT_PROMPT

        try:
            result = await asyncio.to_thread(
                self._call_vision_api, b64_image, prompt
            )
        except VisionError:
            raise
        except Exception as exc:
            raise VisionError(f"Vision API call failed: {exc}") from exc

        self._last_call = time.monotonic()
        self._cached_result = result
        return result

    def close(self) -> None:
        """Release the OpenAI client."""
        self._client = None
        self._cached_result = None

    # ── internal ──────────────────────────────────────────────────

    @property
    def _openai_client(self):
        """Lazy-initialise the OpenAI client."""
        if self._client is None:
            try:
                import openai

                self._client = openai.OpenAI(api_key=self._api_key)
                logger.info("OpenAI client initialised for Vision (%s)", self._model)
            except Exception:
                logger.exception("Failed to initialise OpenAI client")
                raise
        return self._client

    def _call_vision_api(self, b64_image: str, prompt: str) -> str:
        """Synchronous GPT-4o Vision call (run from a worker thread)."""
        import openai as _openai
        try:
            response = self._openai_client.chat.completions.create(
                model=self._model,
                max_tokens=self._max_tokens,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{b64_image}",
                                    "detail": "low",
                                },
                            },
                        ],
                    }
                ],
            )
        except _openai.RateLimitError:
            # Quota exhausted — fail immediately, don't retry.
            self._quota_exhausted = True
            raise VisionError("OpenAI quota exhausted") from None

        choice = response.choices[0]
        text = choice.message.content or ""
        logger.debug("Vision response (%d chars): %s", len(text), text[:120])
        return text.strip()
