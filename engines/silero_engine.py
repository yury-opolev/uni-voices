from __future__ import annotations
from typing import Iterator

import numpy as np

from .base import Persona

# Pure persona catalogue (importable without torch).
# Silero v4 Russian speakers. Genders per the model card.
SILERO_PERSONAS: list[Persona] = [
    Persona("kseniya", "ru", "female", "Silero v4 — Kseniya", default=True),
    Persona("baya", "ru", "female", "Silero v4 — Baya"),
    Persona("xenia", "ru", "female", "Silero v4 — Xenia"),
    Persona("aidar", "ru", "male", "Silero v4 — Aidar", default=True),
    Persona("eugene", "ru", "male", "Silero v4 — Eugene"),
]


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
        audio = self._model.apply_tts(
            text=text, speaker=voice, sample_rate=self.native_sample_rate)
        arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        yield arr.reshape(-1).astype(np.float32)
