"""Microphone audio level monitoring and silence detection."""

import logging
import time
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)


class AudioMonitor:
    """Monitors microphone audio levels and detects prolonged silence.

    Integrates with AudioCapture by processing the same audio chunks.
    Publishes level updates via callback for GUI display.

    Parameters
    ----------
    on_level : callable, optional
        Called with (rms: float, peak: float) on each chunk. Values 0.0-1.0.
    on_silence_warning : callable, optional
        Called when silence detected for longer than silence_threshold_s.
    silence_threshold_s : float
        Seconds of near-silence before warning. Default 10.
    silence_rms_floor : float
        RMS below this is considered silence. Default 0.005 (relative to int16 max).
    """

    def __init__(
        self,
        on_level: Optional[Callable[[float, float], None]] = None,
        on_silence_warning: Optional[Callable[[], None]] = None,
        silence_threshold_s: float = 10.0,
        silence_rms_floor: float = 0.005,
    ) -> None:
        self._on_level = on_level
        self._on_silence_warning = on_silence_warning
        self._silence_threshold_s = silence_threshold_s
        self._silence_rms_floor = silence_rms_floor

        self._silence_start: Optional[float] = None
        self._silence_warned = False

    def process_chunk(self, pcm_bytes: bytes) -> None:
        """Process a PCM16 audio chunk and compute levels.

        Call this from the AudioCapture callback with each chunk.

        Args:
            pcm_bytes: Raw PCM16 (int16) audio bytes.
        """
        try:
            samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
            if len(samples) == 0:
                return

            # Normalize to 0.0-1.0 range
            max_val = 32768.0
            normalized = samples / max_val

            rms = float(np.sqrt(np.mean(normalized ** 2)))
            peak = float(np.max(np.abs(normalized)))

            # Publish levels
            if self._on_level is not None:
                self._on_level(rms, peak)

            # Silence detection
            now = time.monotonic()
            if rms < self._silence_rms_floor:
                if self._silence_start is None:
                    self._silence_start = now
                elif (now - self._silence_start) >= self._silence_threshold_s:
                    if not self._silence_warned:
                        self._silence_warned = True
                        logger.warning(
                            "Microphone silence detected for %.0fs — "
                            "check mic connection",
                            now - self._silence_start,
                        )
                        if self._on_silence_warning is not None:
                            self._on_silence_warning()
            else:
                self._silence_start = None
                self._silence_warned = False

        except Exception:
            logger.debug("AudioMonitor.process_chunk error", exc_info=True)
