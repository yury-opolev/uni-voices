from __future__ import annotations
import re
from typing import Iterator

import numpy as np

from .base import GpuEngine, Persona, _log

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


class SileroEngine(GpuEngine):
    """Silero v4 Russian TTS on the GPU. 48 kHz mono float32 (whole-utterance).

    torch is imported lazily so this module is importable without it. Idle VRAM
    unload + lazy reload come from :class:`GpuEngine`.
    """
    name = "silero-v5-russian"
    native_sample_rate = 48000

    def __init__(self) -> None:
        self._init_idle()
        self._model = None
        self._initial_build()

    def _build(self) -> None:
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

    def _release(self) -> None:
        self._model = None

    def voices(self) -> list[Persona]:
        return list(SILERO_PERSONAS)

    def _synth(self, text: str, voice: str, language: str | None) -> Iterator[np.ndarray]:
        # Silero synthesises a whole utterance; emit it as a single chunk.
        prepared = prepare_text(text)
        if not prepared:
            return  # nothing pronounceable -> empty stream (never an error)
        try:
            audio = self._model.apply_tts(
                text=prepared, speaker=voice, sample_rate=self.native_sample_rate)
        except ValueError:
            # Silero's rejection of text/speaker it cannot synthesise; operational
            # faults (CUDA, OOM, ...) are not ValueError and propagate.
            _log.warning("silero rejected input for voice '%s' (%d chars)",
                         voice, len(prepared), exc_info=True)
            return
        arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        yield arr.reshape(-1).astype(np.float32)
