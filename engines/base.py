from __future__ import annotations
import logging
import threading
import time
from dataclasses import dataclass
from typing import Iterator, Protocol, runtime_checkable

import numpy as np

CANONICAL_SAMPLE_RATE = 48000  # all engines normalise to this on the wire

_log = logging.getLogger("uni-voices")


@dataclass(frozen=True)
class Persona:
    """One concrete, gender-tagged voice for a language."""
    id: str            # voice id, e.g. "af_heart"
    language: str      # ISO 639-1, e.g. "en"
    gender: str        # "male" | "female"
    description: str = ""
    default: bool = False  # chosen for (language, gender) when no voice given


@runtime_checkable
class TtsEngine(Protocol):
    name: str
    native_sample_rate: int

    @property
    def loaded(self) -> bool: ...

    def voices(self) -> list[Persona]: ...

    def synth_stream(self, text: str, voice: str, language: str | None) -> Iterator[np.ndarray]:
        """Yield mono float32 numpy chunks in [-1, 1] at native_sample_rate."""
        ...


def to_pcm16(chunk: np.ndarray) -> bytes:
    """float32 mono [-1,1] -> little-endian int16 PCM bytes."""
    clipped = np.clip(chunk.reshape(-1), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def resample_f32(chunk: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear resample mono float32. Identity when rates match."""
    if src_rate == dst_rate or chunk.size == 0:
        return chunk.reshape(-1)
    x = chunk.reshape(-1)
    n_dst = int(round(x.size * dst_rate / src_rate))
    if n_dst <= 0:
        return np.zeros(0, dtype=np.float32)
    src_idx = np.linspace(0, x.size - 1, num=n_dst, dtype=np.float64)
    return np.interp(src_idx, np.arange(x.size), x).astype(np.float32)


class GpuEngine:
    """Base for the GPU TTS engines that adds idle VRAM unload (Ollama-style).

    Subclasses implement three hooks:
      * ``_build()``  — construct the model into instance attributes (also sets
                        ``self.device`` / ``self.native_sample_rate``). May raise.
      * ``_release()``— drop the model references so the GPU memory can be freed.
      * ``_synth(text, voice, language)`` — yield float32 chunks (the old body).

    ``loaded`` stays True once the engine has built successfully at least once —
    it means "available to serve", and does NOT flip on idle eviction, so the
    synth gate keeps accepting requests and ``synth_stream`` lazily reloads.
    """

    name: str = "?"
    native_sample_rate: int = CANONICAL_SAMPLE_RATE

    def _init_idle(self) -> None:
        self.device = "cpu"
        self._available = False   # built successfully at least once
        self._resident = False    # model currently in VRAM
        self._idle_lock = threading.RLock()
        self._last_used = time.monotonic()

    def _initial_build(self) -> None:
        """Eager build at startup; failures leave the engine unavailable (logged)."""
        try:
            self._build()
            self._available = True
            self._resident = True
        except Exception:  # noqa: BLE001 — engine stays unavailable; /health reports it
            _log.exception("uni-voices engine '%s' failed to load", self.name)
            self._available = False

    @property
    def loaded(self) -> bool:
        return self._available

    @property
    def resident(self) -> bool:
        return self._resident

    def idle_seconds(self) -> float:
        return time.monotonic() - self._last_used

    def evict(self) -> None:
        """Release the model from VRAM. No-op if not currently resident."""
        with self._idle_lock:
            if not self._resident:
                return
            try:
                self._release()
            finally:
                self._resident = False
            try:
                import torch
                if self.device == "cuda":
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            _log.info("uni-voices engine '%s' evicted from %s (idle)", self.name, self.device)

    def ensure_resident(self) -> None:
        with self._idle_lock:
            if self._available and not self._resident:
                self._build()
                self._resident = True
                _log.info("uni-voices engine '%s' reloaded to %s", self.name, self.device)

    def synth_stream(self, text: str, voice: str, language: str | None) -> Iterator[np.ndarray]:
        with self._idle_lock:
            self.ensure_resident()
            self._last_used = time.monotonic()
        yield from self._synth(text, voice, language)

    # --- subclass hooks ---
    def _build(self) -> None: raise NotImplementedError
    def _release(self) -> None: raise NotImplementedError
    def _synth(self, text: str, voice: str, language: str | None) -> Iterator[np.ndarray]: raise NotImplementedError
