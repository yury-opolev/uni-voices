from __future__ import annotations
import hashlib
import re
from pathlib import Path
from typing import Iterator

import numpy as np

from .base import GpuEngine, NothingToSpeak, Persona, _log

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


# Same checksum as scripts/prefetch_models.py (a test keeps them equal): the build verifies the
# baked weights, and the runtime re-verifies them before loading anything.
SILERO_SHA256 = "896ab96347d5bd781ab97959d4fd6885620e5aab52405d3445626eb7c1414b00"
_REPO_DIR = "snakers4_silero-models_master"
_MODEL_FILE = Path("src") / "silero" / "model" / "v4_ru.pt"


def verified_local_repo(hub_dir: str) -> Path:
    """The baked silero-models checkout, after checking its weights against the pinned checksum.

    Raises instead of falling back to a network download: the runtime must serve only the
    weights the build verified."""
    repo = Path(hub_dir) / _REPO_DIR
    model = repo / _MODEL_FILE
    if not model.is_file():
        raise RuntimeError(f"Silero baked model missing at {model}; refusing to download at runtime")
    if hashlib.sha256(model.read_bytes()).hexdigest() != SILERO_SHA256:
        raise RuntimeError("Silero baked weights differ from the verified checksum")
    return repo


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
        repo = verified_local_repo(torch.hub.get_dir())
        model, _ = torch.hub.load(
            repo_or_dir=str(repo),
            source="local",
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
            raise NothingToSpeak("no Cyrillic text for the Russian model")
        try:
            audio = self._model.apply_tts(
                text=prepared, speaker=voice, sample_rate=self.native_sample_rate)
        except ValueError:
            # Silero's rejection of text/speaker it cannot synthesise; operational
            # faults (CUDA, OOM, ...) are not ValueError and propagate.
            _log.warning("silero rejected input for voice '%s' (%d chars)",
                         voice, len(prepared), exc_info=True)
            raise NothingToSpeak("silero rejected the text") from None
        arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        yield arr.reshape(-1).astype(np.float32)
