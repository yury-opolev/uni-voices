from __future__ import annotations
from typing import Iterator
import numpy as np
from .base import Persona


class EchoEngine:
    """Deterministic test engine: emits silence sized to the text length.

    Length = 1 sample per character so tests can assert exact byte counts.
    No GPU, no models -- the backbone of the GPU-free test suite.
    """
    name = "echo"
    native_sample_rate = 24000
    device = "cpu"

    def __init__(self, personas: list[Persona] | None = None, fail: bool = False,
                 empty: bool = False):
        self._loaded = True
        self._fail = fail
        self._empty = empty
        self._personas = personas or [
            Persona("e_fem", "en", "female", "Echo female", default=True),
            Persona("e_male", "en", "male", "Echo male", default=True),
        ]

    @property
    def loaded(self) -> bool:
        return self._loaded

    def voices(self) -> list[Persona]:
        return list(self._personas)

    def synth_stream(self, text: str, voice: str, language: str | None) -> Iterator[np.ndarray]:
        if self._fail:
            raise RuntimeError("echo engine forced failure")
        if self._empty:
            return  # valid-but-unpronounceable input: yield nothing (-> 200 empty body)
        # two chunks so streaming behaviour is exercised
        n = max(1, len(text))
        yield np.zeros(n, dtype=np.float32)
        yield np.zeros(n, dtype=np.float32)
