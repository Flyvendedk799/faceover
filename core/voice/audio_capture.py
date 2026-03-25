"""Microphone audio capture using PyAudio.

Captures PCM16 mono audio at 24 kHz and delivers chunks via callback.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, Optional, TYPE_CHECKING

import pyaudio

import config

if TYPE_CHECKING:
    from core.voice.audio_monitor import AudioMonitor

logger = logging.getLogger(__name__)

# PyAudio format constant for signed 16-bit PCM
_PA_FORMAT = pyaudio.paInt16


class AudioCapture:
    """Streams audio from the default microphone.

    Parameters
    ----------
    on_audio : callable(bytes) -> None
        Called on the PyAudio callback thread with each chunk of raw PCM16
        bytes (little-endian, mono, 24 kHz).  The chunk length equals
        ``config.AUDIO_CHUNK_SAMPLES * 2`` bytes (2 bytes per int16 sample).
    sample_rate : int
        Sampling rate in Hz.  Defaults to ``config.AUDIO_SAMPLE_RATE``.
    chunk_samples : int
        Number of samples per chunk.  Defaults to ``config.AUDIO_CHUNK_SAMPLES``.
    """

    def __init__(
        self,
        on_audio: Callable[[bytes], None],
        sample_rate: int = config.AUDIO_SAMPLE_RATE,
        chunk_samples: int = config.AUDIO_CHUNK_SAMPLES,
        audio_monitor: Optional["AudioMonitor"] = None,
    ) -> None:
        self._on_audio = on_audio
        self._sample_rate = sample_rate
        self._chunk_samples = chunk_samples
        self._monitor = audio_monitor

        self._pa: Optional[pyaudio.PyAudio] = None
        self._stream: Optional[pyaudio.Stream] = None
        self._running = threading.Event()

    # ------------------------------------------------------------------ public

    def start(self) -> None:
        """Open the microphone stream and begin delivering chunks."""
        if self._running.is_set():
            logger.warning("AudioCapture already running")
            return

        self._pa = pyaudio.PyAudio()
        self._stream = self._pa.open(
            format=_PA_FORMAT,
            channels=config.AUDIO_CHANNELS,
            rate=self._sample_rate,
            input=True,
            frames_per_buffer=self._chunk_samples,
            stream_callback=self._callback,
        )
        self._running.set()
        self._stream.start_stream()
        logger.info(
            "AudioCapture started  rate=%d  chunk=%d samples",
            self._sample_rate,
            self._chunk_samples,
        )

    def stop(self) -> None:
        """Stop the microphone stream and release resources."""
        if not self._running.is_set():
            return

        self._running.clear()

        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None

        logger.info("AudioCapture stopped")

    @property
    def is_running(self) -> bool:
        return self._running.is_set()

    # ---------------------------------------------------------------- internal

    def _callback(
        self,
        in_data: Optional[bytes],
        frame_count: int,
        time_info: dict,
        status_flags: int,
    ) -> tuple[None, int]:
        """PyAudio stream callback -- runs on a dedicated audio thread."""
        if status_flags:
            logger.debug("PyAudio status flags: %d", status_flags)

        if in_data and self._running.is_set():
            try:
                self._on_audio(in_data)
            except Exception:
                logger.exception("Error in audio capture callback")

            if self._monitor is not None:
                try:
                    self._monitor.process_chunk(in_data)
                except Exception:
                    pass

        return (None, pyaudio.paContinue)
