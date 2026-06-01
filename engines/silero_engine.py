from __future__ import annotations
import re
from typing import Iterator

import numpy as np

from .base import Persona

# Pure persona catalogue (importable without torch).
# Russian speakers from the Silero `v4_ru` torch.hub model (the current Silero
# Russian TTS bundle). The engine NAME is kept as "silero-v5-russian" to match
# the voiceIds already used by the consuming Cortex config; the underlying
# torch.hub model is v4_ru. Genders per the model card.
SILERO_PERSONAS: list[Persona] = [
    Persona("kseniya", "ru", "female", "Silero RU — Kseniya", default=True),
    Persona("baya", "ru", "female", "Silero RU — Baya"),
    Persona("xenia", "ru", "female", "Silero RU — Xenia"),
    Persona("aidar", "ru", "male", "Silero RU — Aidar", default=True),
    Persona("eugene", "ru", "male", "Silero RU — Eugene"),
]


_CYRILLIC_RE = re.compile(r"[Ѐ-ӿԀ-ԯ]")


def has_cyrillic(text: str) -> bool:
    """True if the text contains at least one Cyrillic letter."""
    return bool(_CYRILLIC_RE.search(text or ""))


def prepare_text(text: str) -> str:
    """Text to hand to Silero, or empty string when there is nothing the Russian
    model can pronounce (no Cyrillic). Pre-filtering keeps the engine off
    un-pronounceable Latin/punctuation fragments entirely."""
    return text if has_cyrillic(text) else ""


class SileroEngine:
    """Silero v4 Russian TTS on the GPU. 48 kHz mono float32 (whole-utterance).

    torch is imported lazily so this module is importable without it.
    """
    name = "silero-v5-russian"
    native_sample_rate = 48000

    def __init__(self) -> None:
        self.device = "cpu"
        self._loaded = False
        self._model = None
        try:
            import torch

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-models",
                model="silero_tts",
                language="ru",
                speaker="v4_ru",
            )
            model.to(self.device)
            self._model = model
            self._loaded = True
        except Exception:  # noqa: BLE001 — engine stays not-loaded; /health reports it
            self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def voices(self) -> list[Persona]:
        return list(SILERO_PERSONAS)

    def synth_stream(self, text: str, voice: str, language: str | None) -> Iterator[np.ndarray]:
        # Silero synthesises a whole utterance; emit it as a single chunk.
        prepared = prepare_text(text)
        if not prepared:
            return  # nothing pronounceable -> empty stream (never an error)
        try:
            audio = self._model.apply_tts(
                text=prepared, speaker=voice, sample_rate=self.native_sample_rate)
        except Exception:  # noqa: BLE001 — bad input must not raise/500; yield nothing
            return
        arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        yield arr.reshape(-1).astype(np.float32)
