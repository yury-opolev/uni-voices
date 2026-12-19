#!/usr/bin/env python3
"""Build-time model prefetch.

Downloads every engine's weights into the image's Hugging Face / torch.hub
caches during ``docker build`` (which has network access) so the *running*
container needs no internet at all. The engines load purely from these
populated caches at runtime.

Any download failure raises and fails the build — so a green build is a
guarantee that the resulting image is offline-capable. Everything runs on CPU
here (the GPU is not present during build); the weights are device-agnostic on
disk and get placed on CUDA at runtime.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys

KOKORO_REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
SILERO_SHA256 = "896ab96347d5bd781ab97959d4fd6885620e5aab52405d3445626eb7c1414b00"


def prefetch_kokoro() -> None:
    """Kokoro-82M weights + voices, plus the misaki/spaCy g2p data that
    ``KPipeline`` pulls on first construction."""
    print(">> Kokoro: hexgrad/Kokoro-82M (+ voices, misaki/spaCy g2p)", flush=True)
    from huggingface_hub import snapshot_download

    snapshot_download("hexgrad/Kokoro-82M", revision=KOKORO_REVISION)
    # Construct once on CPU to trigger the misaki g2p + spaCy ontonotes download
    # (the GitHub asset seen failing at runtime) into the baked cache.
    from kokoro import KPipeline

    KPipeline(lang_code="a")
    home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    ref = home / "hub" / "models--hexgrad--Kokoro-82M" / "refs" / "main"
    if ref.read_text(encoding="utf-8").strip() != KOKORO_REVISION:
        raise ValueError("Kokoro runtime weights differ from the approved quality baseline")


def prefetch_roest() -> None:
    """CoRal Røst-v3 chatterbox checkpoint, plus any base assets that
    ``ChatterboxMultilingualTTS.from_local`` needs (forced by loading on CPU)."""
    print(">> Røst: CoRal-project/roest-v3-chatterbox-500m", flush=True)
    from huggingface_hub import snapshot_download

    model_dir = snapshot_download(
        "CoRal-project/roest-v3-chatterbox-500m",
        allow_patterns=["*.safetensors", "*.json", "*.pt", "*.wav"],
    )
    # Load on CPU so any extra hub assets (tokenizers/base model) are fetched and
    # cached now, and the checkpoint is proven loadable.
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    ChatterboxMultilingualTTS.from_local(model_dir, device="cpu")


def prefetch_silero() -> None:
    """Silero v4_ru via torch.hub (caches the repo + weights under TORCH_HOME)."""
    print(">> Silero: snakers4/silero-models v4_ru", flush=True)
    import torch

    torch.hub.load(
        repo_or_dir="snakers4/silero-models",
        model="silero_tts",
        language="ru",
        speaker="v4_ru",
    )
    model = Path(torch.hub.get_dir()) / "snakers4_silero-models_master" / "src" / "silero" / "model" / "v4_ru.pt"
    if hashlib.sha256(model.read_bytes()).hexdigest() != SILERO_SHA256:
        raise ValueError("Silero runtime weights differ from the approved quality baseline")


def main() -> int:
    for prefetch in (prefetch_kokoro, prefetch_roest, prefetch_silero):
        prefetch()
    print("prefetch complete — all engine weights baked into the image", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
