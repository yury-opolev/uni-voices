from __future__ import annotations
import logging
import os
from contextlib import asynccontextmanager
from typing import Iterator

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from engines.base import CANONICAL_SAMPLE_RATE, resample_f32, to_pcm16
from registry import (EngineRegistry, UnknownEngine, UnknownVoice,
                      UnsupportedLanguage)

logger = logging.getLogger("uni-voices")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

_VALID_GENDERS = {"male", "female"}

# Replaced at startup (real engines via lifespan) or by tests (echo via conftest).
# Module-level so the GPU-free test suite can inject a registry before the app
# starts — the lazy torch import in lifespan then never runs.
REGISTRY: EngineRegistry | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global REGISTRY
    if REGISTRY is None:
        # Imported lazily so importing this module / running tests never loads torch.
        from engines.kokoro_engine import KokoroEngine
        from engines.roest_engine import RoestEngine
        from engines.silero_engine import SileroEngine
        REGISTRY = EngineRegistry([KokoroEngine(), RoestEngine(), SileroEngine()])
    yield


app = FastAPI(title="uni-voices unified TTS", lifespan=lifespan)


def _registry() -> EngineRegistry:
    if REGISTRY is None:
        raise HTTPException(status_code=503, detail="registry not initialised")
    return REGISTRY


class SynthRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    engine: str | None = None
    voice: str | None = None
    language: str | None = None
    gender: str | None = None
    sampleRate: int = Field(default=CANONICAL_SAMPLE_RATE, gt=0, le=48000)


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse(_registry().health(), status_code=200)


@app.get("/voices")
def voices(engine: str | None = None, language: str | None = None,
           gender: str | None = None) -> list[dict]:
    return _registry().voices(engine=engine, language=language, gender=gender)


@app.get("/languages")
def languages() -> list[dict]:
    return _registry().languages()


@app.post("/v1/synthesize/stream")
def synthesize_stream(req: SynthRequest):
    reg = _registry()

    if req.gender is not None and req.gender not in _VALID_GENDERS:
        raise HTTPException(status_code=400, detail=f"unknown gender '{req.gender}'")

    try:
        if req.engine and req.voice:
            engine_name, voice = reg.resolve_explicit(req.engine, req.voice)
        elif req.language:
            engine_name, voice = reg.resolve(req.language, req.gender)
        else:
            raise HTTPException(status_code=400,
                                detail="provide engine+voice or language[+gender]")
    except (UnknownEngine, UnknownVoice) as ex:
        raise HTTPException(status_code=400, detail=f"unknown selection: {ex}") from ex
    except UnsupportedLanguage as ex:
        raise HTTPException(status_code=400, detail=f"unsupported language: {ex}") from ex

    engine = reg.get(engine_name)
    if not engine.loaded:
        raise HTTPException(status_code=503, detail=f"engine '{engine_name}' not loaded")

    src_rate = engine.native_sample_rate
    dst_rate = req.sampleRate

    def encode(chunk) -> bytes:
        arr = np.asarray(chunk, dtype=np.float32)
        if dst_rate != src_rate:
            arr = resample_f32(arr, src_rate, dst_rate)
        return to_pcm16(arr) if arr.size else b""

    # Prime the first chunk *before* the response is constructed so a synchronous
    # synthesis failure surfaces as HTTP 500 (StreamingResponse has already sent
    # 200 + headers once it returns, so failures after the first chunk can only
    # truncate the body — that is inherent to streaming and documented in api.md).
    raw = engine.synth_stream(req.text, voice, req.language)
    iterator = iter(raw)
    try:
        first = next(iterator, None)
    except Exception as ex:  # noqa: BLE001 — boundary: map engine failure to 500
        logger.exception("synthesis failed for %s/%s", engine_name, voice)
        raise HTTPException(status_code=500, detail=f"synthesis failed: {ex}") from ex

    def body() -> Iterator[bytes]:
        if first is not None:
            data = encode(first)
            if data:
                yield data
        for chunk in iterator:
            data = encode(chunk)
            if data:
                yield data

    headers = {
        "X-Sample-Rate": str(dst_rate),
        "X-Channels": "1",
        "X-Engine": engine_name,
        "X-Voice": voice,
    }
    return StreamingResponse(body(), media_type="audio/pcm", headers=headers)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")),
                log_level="info")
