# Unified GPU TTS image. One CUDA runtime serving all engines.
# Requires NVIDIA Container Toolkit on the host (Docker Desktop on Windows
# handles this when WSL2 GPU passthrough is enabled).
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface \
    TORCH_HOME=/root/.cache/torch \
    PATH=/opt/venv/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip \
        ffmpeg libsndfile1 espeak-ng \
        ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv && pip install --upgrade pip

WORKDIR /app

COPY requirements.txt .
# Engine model libraries (Phase B) install from the cu124 wheel index; the core
# API deps resolve from PyPI. Keeping one index call keeps torch on one CUDA.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cu124 \
        -r requirements.txt

# Bake all engine model weights into the image (build has network; runtime does
# not need any). A failure here fails the build, guaranteeing an offline image.
# Done BEFORE copying app/engine code: prefetch_models.py is self-contained
# (it doesn't import the engines), so app/engine edits no longer re-trigger the
# multi-GB model downloads on rebuild.
COPY scripts/ ./scripts/
RUN python scripts/prefetch_models.py
# Runtime loads only the verified baked weights; never resolve or fetch Hugging Face revisions.
ENV HF_HUB_OFFLINE=1

COPY app.py registry.py streaming.py engine_selection.py ./
COPY engines/ ./engines/

EXPOSE 8000

# Long start-period: first boot downloads model weights before /health reports
# all engines loaded.
HEALTHCHECK --interval=30s --timeout=10s --start-period=900s --retries=3 \
    CMD python -c "import urllib.request,sys; \
        r=urllib.request.urlopen('http://localhost:8000/health'); \
        sys.exit(0 if r.status==200 else 1)" || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "5"]
