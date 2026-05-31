from __future__ import annotations
from typing import Iterator

import numpy as np

from .base import Persona

# Pure persona catalogue (importable without torch, so it is unit-testable).
# Kokoro voice ids encode accent/gender: first letter a/b=English(US/UK),
# j=ja, z=zh, k=ko, f=fr, h=hi, i=it, p=pt; second letter f/m = female/male.
KOKORO_PERSONAS: list[Persona] = [
    Persona("af_heart", "en", "female", "American — Heart", default=True),
    Persona("af_bella", "en", "female", "American — Bella"),
    Persona("am_adam", "en", "male", "American — Adam", default=True),
    Persona("am_michael", "en", "male", "American — Michael"),
    Persona("bf_emma", "en", "female", "British — Emma"),
    Persona("bm_george", "en", "male", "British — George"),
]

# Kokoro lang_code per ISO 639-1 (KPipeline uses a single-letter code).
_LANG_CODE = {"en": "a"}


class KokoroEngine:
    """Kokoro TTS on the GPU via the `kokoro` pipeline. 24 kHz mono float32.

    torch / kokoro are imported lazily in __init__ so importing this module
    (e.g. for the persona catalogue or in the GPU-free test suite) does not pull
    in torch.
    """
    name = "kokoro"
    native_sample_rate = 24000

    def __init__(self) -> None:
        self.device = "cpu"
        self._loaded = False
        self._pipelines: dict[str, object] = {}
        try:
            import torch  # noqa: F401
            from kokoro import KPipeline

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            # One pipeline per language code; lang 'a' (English) is the default.
            self._KPipeline = KPipeline
            self._pipelines["a"] = KPipeline(lang_code="a")
            self._loaded = True
        except Exception:  # noqa: BLE001 — engine stays not-loaded; /health reports it
            self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def voices(self) -> list[Persona]:
        return list(KOKORO_PERSONAS)

    def _pipeline_for(self, language: str | None):
        code = _LANG_CODE.get(language or "en", "a")
        if code not in self._pipelines:
            self._pipelines[code] = self._KPipeline(lang_code=code)
        return self._pipelines[code]

    def synth_stream(self, text: str, voice: str, language: str | None) -> Iterator[np.ndarray]:
        pipeline = self._pipeline_for(language)
        # KPipeline yields (graphemes, phonemes, audio) per segment; stream each
        # segment so playback can start before the whole sentence finishes.
        for _graphemes, _phonemes, audio in pipeline(text, voice=voice):
            arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
            yield arr.reshape(-1).astype(np.float32)
