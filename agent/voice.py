"""Voice messages to text on the bot's own CPU: the Claude API doesn't take audio.

faster-whisper does the recognition. The model is loaded on the first voice message and unloaded
after a while without them, so its memory is taken only when someone talks to the bot. One message
is recognized at a time: the server is small. The libraries come with the `voice` extra; without
them the bot asks for text instead.
"""

from __future__ import annotations

import asyncio
import gc
import importlib.util
import io
import logging
import time
from pathlib import Path

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000  # what Whisper listens at


def available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def decode(data: bytes):
    """Any audio PyAV can read (Telegram voice is OGG/Opus) as 16 kHz mono float32 samples.
    faster-whisper's own decoder passes PyAV an argument newer PyAV versions don't take."""
    import av
    import numpy as np

    chunks = []
    with av.open(io.BytesIO(data)) as container:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        for frame in container.decode(container.streams.audio[0]):
            chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
        chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


class Transcriber:
    def __init__(self, model: str, cache_dir: Path, language: str | None = "ru", idle_seconds: int = 600):
        self.model_name = model
        self.cache_dir = cache_dir
        self.language = language or None  # None: detect the language
        self.idle_seconds = idle_seconds
        self._model = None
        self._lock = asyncio.Lock()
        self._used_at = 0.0
        self._unloader: asyncio.Task | None = None

    async def transcribe(self, data: bytes) -> str:
        async with self._lock:
            try:
                # In a thread, so the bot keeps answering others while the CPU is busy.
                return await asyncio.to_thread(self._recognize, data)
            finally:
                self._used_at = time.monotonic()
                if self._unloader is None or self._unloader.done():
                    self._unloader = asyncio.create_task(self._unload_when_idle())

    def _recognize(self, data: bytes) -> str:
        audio = decode(data)
        if self._model is None:
            from faster_whisper import WhisperModel

            started = time.monotonic()
            self._model = WhisperModel(
                self.model_name, device="cpu", compute_type="int8", download_root=str(self.cache_dir)
            )
            log.info("Speech model %s loaded in %.1fs", self.model_name, time.monotonic() - started)
        started = time.monotonic()
        segments, info = self._model.transcribe(audio, language=self.language, vad_filter=True, beam_size=1)
        text = " ".join(s.text.strip() for s in segments).strip()
        log.info("Recognized %.0fs of speech in %.0fs", info.duration, time.monotonic() - started)
        return text

    async def _unload_when_idle(self) -> None:
        while True:
            quiet = time.monotonic() - self._used_at
            if quiet < self.idle_seconds or self._lock.locked():
                await asyncio.sleep(max(self.idle_seconds - quiet, 1.0))
                continue
            self._model = None
            gc.collect()
            log.info("Speech model unloaded after %ss without voice messages", self.idle_seconds)
            return
