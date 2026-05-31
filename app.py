from __future__ import annotations
import logging
import os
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

# Replaced at startup (real engines) or by tests (echo). Module-level so the test
# suite can inject a GPU-free registry via conftest before the app starts.
REGISTRY: EngineRegistry | None = None

app = FastAPI(title="uni-voices unified TTS")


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
    sampleRate: int = CANONICAL_SAMPLE_RATE


@app.on_event("startup")
def _startup() -> None:
    global REGISTRY
    if REGISTRY is not None:
        return
    # Real engines constructed here; imported lazily so tests never load torch.
    from engines.kokoro_engine import KokoroEngine
    from engines.roest_engine import RoestEngine
    from engines.silero_engine import SileroEngine
    REGISTRY = EngineRegistry([KokoroEngine(), RoestEngine(), SileroEngine()])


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

    def gen() -> Iterator[bytes]:
        for chunk in engine.synth_stream(req.text, voice, req.language):
            arr = np.asarray(chunk, dtype=np.float32)
            if dst_rate != src_rate:
                arr = resample_f32(arr, src_rate, dst_rate)
            if arr.size:
                yield to_pcm16(arr)

    headers = {
        "X-Sample-Rate": str(dst_rate),
        "X-Channels": "1",
        "X-Engine": engine_name,
        "X-Voice": voice,
    }
    return StreamingResponse(gen(), media_type="audio/pcm", headers=headers)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")),
                log_level="info")
