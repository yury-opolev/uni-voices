from __future__ import annotations
from dataclasses import dataclass
from typing import Iterator, Protocol, runtime_checkable

import numpy as np

CANONICAL_SAMPLE_RATE = 48000  # all engines normalise to this on the wire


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
