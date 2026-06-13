from __future__ import annotations
import glob
import os
from typing import Iterator

import numpy as np

from .base import GpuEngine, Persona

# Pure persona catalogue (importable without torch).
# CoRal Røst-v3 speaker genders verified empirically (danish-tts spike):
# "mic" is MALE, "nic" is FEMALE (the upstream README had these reversed).
ROEST_PERSONAS: list[Persona] = [
    Persona("nic", "da", "female", "Røst-v3 Danish (female)", default=True),
    Persona("mic", "da", "male", "Røst-v3 Danish (male)", default=True),
]

MODEL_REPO = "CoRal-project/roest-v3-chatterbox-500m"
LANGUAGE_ID = "da"

# Generation parameters from the CoRal README's recommended samples.
GEN_PARAMS = {
    "temperature": 0.8,
    "top_p": 0.95,
    "cfg_weight": 0.5,
    "min_p": 0.05,
    "repetition_penalty": 2.0,
}


def _build_voice_reference(model_dir: str, speaker: str):
    """Concatenate the repo's sample clips for a speaker into one reference WAV
    (a longer reference gives the voice-cloning path a more stable timbre)."""
    import torch
    import torchaudio

    samples = sorted(glob.glob(os.path.join(model_dir, "audio_samples", f"*_{speaker}_*.wav")))
    if not samples:
        return None
    sample_rate = None
    waves = []
    for sample in samples:
        wav, file_sr = torchaudio.load(sample)
        if sample_rate is None:
            sample_rate = file_sr
        if file_sr != sample_rate:
            wav = torchaudio.functional.resample(wav, file_sr, sample_rate)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        waves.append(wav)
    combined = torch.cat(waves, dim=1)
    out_path = os.path.join(model_dir, f"_ref_{speaker}.wav")
    torchaudio.save(out_path, combined, sample_rate)
    return out_path


class RoestEngine(GpuEngine):
    """CoRal Røst-v3 Danish TTS (chatterbox multilingual) on the GPU.

    Ports the proven lib/danish-tts logic into the engine shape. torch /
    chatterbox / huggingface_hub are imported lazily. Idle VRAM unload + lazy
    reload come from :class:`GpuEngine`.
    """
    name = "roest-da"
    native_sample_rate = 24000  # overwritten from model.sr once loaded

    def __init__(self) -> None:
        self._init_idle()
        self._model = None
        self._voice_refs: dict[str, str] = {}
        self._initial_build()

    def _build(self) -> None:
        import torch  # noqa: F401
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        from huggingface_hub import snapshot_download

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model_dir = snapshot_download(
            repo_id=MODEL_REPO,
            token=os.getenv("HF_TOKEN") or None,
            allow_patterns=["*.safetensors", "*.json", "*.pt", "*.wav"],
        )
        self._model = ChatterboxMultilingualTTS.from_local(model_dir, device=self.device)
        self.native_sample_rate = int(self._model.sr)
        # Voice references are cheap to (re)build and only needed once; skip if present.
        for speaker in ("mic", "nic"):
            if speaker not in self._voice_refs:
                ref = _build_voice_reference(model_dir, speaker)
                if ref is not None:
                    self._voice_refs[speaker] = ref

    def _release(self) -> None:
        self._model = None

    def voices(self) -> list[Persona]:
        return list(ROEST_PERSONAS)

    def _synth(self, text: str, voice: str, language: str | None) -> Iterator[np.ndarray]:
        audio_prompt_path = self._voice_refs.get(voice)
        stream_fn = getattr(self._model, "generate_stream", None)
        if callable(stream_fn):
            for chunk in stream_fn(text, language_id=LANGUAGE_ID,
                                   audio_prompt_path=audio_prompt_path, **GEN_PARAMS):
                yield self._to_f32(chunk)
        else:
            wav = self._model.generate(text, language_id=LANGUAGE_ID,
                                       audio_prompt_path=audio_prompt_path, **GEN_PARAMS)
            yield self._to_f32(wav)

    @staticmethod
    def _to_f32(wav) -> np.ndarray:
        arr = wav.detach().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav)
        return arr.reshape(-1).astype(np.float32)
