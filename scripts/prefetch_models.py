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

import sys


def prefetch_kokoro() -> None:
    """Kokoro-82M weights + voices, plus the misaki/spaCy g2p data that
    ``KPipeline`` pulls on first construction."""
    print(">> Kokoro: hexgrad/Kokoro-82M (+ voices, misaki/spaCy g2p)", flush=True)
    from huggingface_hub import snapshot_download

    snapshot_download("hexgrad/Kokoro-82M")
    # Construct once on CPU to trigger the misaki g2p + spaCy ontonotes download
    # (the GitHub asset seen failing at runtime) into the baked cache.
    from kokoro import KPipeline

    KPipeline(lang_code="a")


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


def main() -> int:
    for prefetch in (prefetch_kokoro, prefetch_roest, prefetch_silero):
        prefetch()
    print("prefetch complete — all engine weights baked into the image", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
