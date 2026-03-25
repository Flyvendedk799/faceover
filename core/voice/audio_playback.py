"""Audio playback using sounddevice.

Plays PCM16 mono audio at 24 kHz from a thread-safe queue.
Supports interruption (queue clear) for barge-in behaviour.
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Callable, Optional, Tuple

import numpy as np
import sounddevice as sd

import config

logger = logging.getLogger(__name__)


class AudioPlayback:
    """Plays back PCM16 24 kHz mono audio streamed from the Realtime API.

    Audio chunks are enqueued from any thread and drained by a dedicated
    playback thread that writes to ``sounddevice``.

    Parameters
    ----------
    sample_rate : int
        Playback sample rate.  Defaults to ``config.AUDIO_SAMPLE_RATE``.
    block_size : int
        Number of samples per write to the output device.  A smaller value
        reduces latency; a larger value reduces the chance of underruns.
        Defaults to ``config.AUDIO_CHUNK_SAMPLES``.
    on_level : callable, optional
        Called with ``(rms, peak)`` floats (0.0--1.0) for each chunk
        written to the output device.  Useful for HUD audio visualisation.
    """

    def __init__(
        self,
        sample_rate: int = config.AUDIO_SAMPLE_RATE,
        block_size: int = config.AUDIO_CHUNK_SAMPLES,
        on_level: Optional[Callable[[float, float], None]] = None,
    ) -> None:
        self._sample_rate = sample_rate
        self._block_size = block_size
        self.on_level = on_level

        self._queue: queue.Queue[Optional[bytes]] = queue.Queue(maxsize=50)
        self._stream: Optional[sd.RawOutputStream] = None
        self._thread: Optional[threading.Thread] = None
        self._running = threading.Event()

    # ------------------------------------------------------------------ public

    def start(self) -> None:
        """Open the output device and begin the playback drain thread."""
        if self._running.is_set():
            logger.warning("AudioPlayback already running")
            return

        self._stream = sd.RawOutputStream(
            samplerate=self._sample_rate,
            channels=config.AUDIO_CHANNELS,
            dtype="int16",
            blocksize=self._block_size,
        )
        self._stream.start()
        self._running.set()

        self._thread = threading.Thread(
            target=self._drain_loop, name="audio-playback", daemon=True
        )
        self._thread.start()
        logger.info(
            "AudioPlayback started  rate=%d  block=%d",
            self._sample_rate,
            self._block_size,
        )

    def stop(self) -> None:
        """Stop playback and release the output device."""
        if not self._running.is_set():
            return

        self._running.clear()
        # Unblock the drain thread if it is waiting on an empty queue.
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        # Flush any remaining data.
        self._flush_queue()
        logger.info("AudioPlayback stopped")

    def enqueue(self, pcm_bytes: bytes) -> None:
        """Add a PCM16 audio chunk to the playback queue.

        If the queue is full the oldest chunk is silently dropped to prevent
        unbounded memory growth.
        """
        if not self._running.is_set():
            return
        try:
            self._queue.put_nowait(pcm_bytes)
        except queue.Full:
            # Drop oldest to make room -- keeps latency bounded.
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(pcm_bytes)
            except queue.Full:
                pass

    def interrupt(self) -> None:
        """Clear the playback queue and flush hardware buffer for barge-in.

        Call this when the user starts speaking (barge-in).
        """
        self._flush_queue()
        self._restart_stream()
        logger.debug("AudioPlayback interrupted -- queue and hardware buffer cleared")

    @property
    def is_running(self) -> bool:
        return self._running.is_set()

    @property
    def is_playing(self) -> bool:
        """True if audio is queued or the stream has buffered data."""
        if not self._running.is_set():
            return False
        if not self._queue.empty():
            return True
        if self._stream is not None and self._stream.active:
            return True
        return False

    # ---------------------------------------------------------------- internal

    def _restart_stream(self) -> None:
        """Close and reopen the output stream to flush the hardware buffer."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass

            try:
                self._stream = sd.RawOutputStream(
                    samplerate=self._sample_rate,
                    channels=config.AUDIO_CHANNELS,
                    dtype="int16",
                    blocksize=self._block_size,
                )
                self._stream.start()
            except Exception:
                logger.exception("Failed to restart audio output stream")
                self._stream = None

    def _drain_loop(self) -> None:
        """Background thread that pulls chunks from the queue and writes
        them to the sounddevice output stream."""
        import time as _time

        consecutive_errors = 0

        while self._running.is_set():
            try:
                data = self._queue.get(timeout=0.02)
            except queue.Empty:
                continue

            if data is None:
                # Sentinel -- exit requested.
                continue

            # ── Compute audio levels before writing ───────────────────
            if self.on_level is not None:
                try:
                    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
                    if len(samples) > 0:
                        # Normalise to 0.0--1.0 range (int16 max = 32767).
                        abs_samples = np.abs(samples) / 32767.0
                        rms = float(np.sqrt(np.mean(samples * samples)) / 32767.0)
                        peak = float(np.max(abs_samples))
                        self.on_level(rms, peak)
                except Exception:
                    pass  # Never let level monitoring break playback.

            if self._stream is not None and self._running.is_set():
                try:
                    self._stream.write(
                        np.frombuffer(data, dtype=np.int16)
                    )
                    consecutive_errors = 0
                except Exception:
                    consecutive_errors += 1
                    if consecutive_errors <= 3:
                        logger.exception("Error writing audio to output device")
                    elif consecutive_errors == 10:
                        logger.critical(
                            "10 consecutive audio write errors -- stopping playback drain"
                        )
                        break
                    _time.sleep(0.01)

    def _flush_queue(self) -> None:
        """Discard every pending item in the queue."""
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
