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


def is_fatal_fault(ex: BaseException) -> bool:
    """Only known context faults are sticky; inspect wrapped model exceptions."""
    errors, seen = [], set()
    while ex is not None and id(ex) not in seen:
        seen.add(id(ex))
        errors.append(ex)
        ex = ex.__cause__ or ex.__context__
    text = " ".join(f"{type(error).__name__} {error}" for error in errors).lower()
    transient = ("out of memory", "outofmemory", "alloc_failed", "not_initialized",
                 "cudaerrormemoryallocation")
    if any(isinstance(error, MemoryError) for error in errors) or any(token in text for token in transient):
        return False
    sticky = ("illegal memory access", "device-side assert", "unspecified launch failure",
              "cuda error: unknown error", "cuda driver error",
              "cudnn_status_execution_failed", "cublas_status_execution_failed",
              "cudnn_status_internal_error")
    return any(token in text for token in sticky)


class NothingToSpeak(Exception):
    """Validated input the engine cannot pronounce (no letters/digits, wrong script, or a
    model rejection of the text). A deliberate no-audio outcome, not a fault."""


class EngineBusy(Exception):
    """An engine already has a live stream; admission does not block threads."""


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
        self._idle_lock = threading.RLock()  # short critical sections only; never held across a yield
        self._last_used = time.monotonic()
        self._active = 0          # live synthesis leases (generators between first and last next())
        self._infer = threading.Semaphore(1)  # one model computation at a time; may be released by any thread
        self._fatal: str | None = None
        self._last_error: str | None = None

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
        return self._available and self._fatal is None

    @property
    def resident(self) -> bool:
        return self._resident

    @property
    def state(self) -> str:
        if self._fatal is not None:
            return "fatal"
        if not self._available:
            return "unavailable"
        if self._active > 0:
            return "inference"
        return "available" if self._resident else "idle"

    def health_info(self) -> dict:
        return {"state": self.state, "activeSynth": self._active,
                "lastError": self._fatal or self._last_error}

    def idle_seconds(self) -> float:
        return time.monotonic() - self._last_used

    def evict(self) -> bool:
        """Release the model from VRAM unless a synthesis is active. True if released."""
        return self.evict_if_idle(0.0)

    def evict_if_idle(self, min_idle_seconds: float) -> bool:
        """Atomically re-check residency, active leases and idleness, then release."""
        with self._idle_lock:
            if not self._resident or self._active > 0 or self.idle_seconds() < min_idle_seconds:
                return False
            try:
                self._release()
            finally:
                self._resident = False
            try:
                import torch
                if self.device == "cuda":
                    torch.cuda.empty_cache()
            except (RuntimeError, ImportError) as ex:
                _log.warning("could not release unused CUDA cache for '%s': %s", self.name, ex)
            _log.info("uni-voices engine '%s' evicted from %s (idle)", self.name, self.device)
            return True

    def ensure_resident(self) -> None:
        with self._idle_lock:
            if self._available and not self._resident:
                self._build()
                self._resident = True
                _log.info("uni-voices engine '%s' reloaded to %s", self.name, self.device)

    def _acquire_lease(self) -> None:
        with self._idle_lock:
            self.ensure_resident()
            self._active += 1
            self._last_used = time.monotonic()

    def _release_lease(self) -> None:
        with self._idle_lock:
            self._active -= 1
            self._last_used = time.monotonic()

    def _record_failure(self, ex: BaseException) -> None:
        if is_fatal_fault(ex):
            self._fatal = f"{type(ex).__name__}: {ex}"
            _log.error("uni-voices engine '%s' is FATAL: %s", self.name, self._fatal)
        else:
            self._last_error = f"{type(ex).__name__}: {ex}"
            _log.exception("uni-voices engine '%s' synthesis failed", self.name)

    def synth_stream(self, text: str, voice: str, language: str | None) -> Iterator[np.ndarray]:
        if self._fatal is not None:
            raise RuntimeError(f"engine '{self.name}' is fatal: {self._fatal}")
        if not any(c.isalnum() for c in text):
            raise NothingToSpeak("text has no pronounceable characters")
        if not self._infer.acquire(blocking=False):
            raise EngineBusy(f"engine '{self.name}' already has an active stream")
        leased = False
        inner = None
        try:
            self._acquire_lease()
            leased = True
            inner = self._synth(text, voice, language)
            while True:
                chunk = next(inner, None)
                if chunk is None:
                    break
                if np.asarray(chunk).size == 0:
                    continue  # an empty segment is not audio; a stream of only these yields nothing
                yield chunk
            self._last_error = None
        except NothingToSpeak:
            self._last_error = None
            raise
        except Exception as ex:  # noqa: BLE001 — classify, then re-raise to the caller
            self._record_failure(ex)
            raise
        finally:
            try:
                if inner is not None:
                    inner.close()
            finally:
                if leased:
                    self._release_lease()
                self._infer.release()

    # --- subclass hooks ---
    def _build(self) -> None: raise NotImplementedError
    def _release(self) -> None: raise NotImplementedError
    def _synth(self, text: str, voice: str, language: str | None) -> Iterator[np.ndarray]: raise NotImplementedError
