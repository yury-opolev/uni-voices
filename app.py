from __future__ import annotations
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi import Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from engines.base import CANONICAL_SAMPLE_RATE, EngineBusy, NothingToSpeak, resample_f32, to_pcm16
from registry import (EngineRegistry, UnknownEngine, UnknownVoice,
                      UnsupportedLanguage)
from streaming import ClosingStreamingResponse, response_body

logger = logging.getLogger("uni-voices")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

_VALID_GENDERS = {"male", "female"}

# Seconds of inactivity after which an engine's model is released from VRAM
# (Ollama-style). The next synth lazy-reloads it (~a few seconds). 0 disables.
IDLE_UNLOAD_SECONDS = int(os.environ.get("UNIVOICES_IDLE_UNLOAD_SECONDS", str(8 * 3600)))


def _reap_once(registry: "EngineRegistry") -> None:
    for e in registry.all():
        try:
            if hasattr(e, "evict_if_idle"):
                e.evict_if_idle(IDLE_UNLOAD_SECONDS)
        except Exception:  # noqa: BLE001
            logger.exception("idle reaper error for engine %s", getattr(e, "name", "?"))


def _start_idle_reaper(registry: "EngineRegistry") -> None:
    if IDLE_UNLOAD_SECONDS <= 0:
        return

    def reap() -> None:
        while True:
            time.sleep(60)
            _reap_once(registry)

    threading.Thread(target=reap, name="idle-unload", daemon=True).start()
    logger.info("uni-voices idle VRAM unload enabled: %ds", IDLE_UNLOAD_SECONDS)

# Replaced at startup (real engines via lifespan) or by tests (echo via conftest).
# Module-level so the GPU-free test suite can inject a registry before the app
# starts — the lazy torch import in lifespan then never runs.
REGISTRY: EngineRegistry | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global REGISTRY
    if REGISTRY is None:
        # Imported lazily so importing this module / running tests never loads torch.
        from engine_selection import build_engines_from_env
        REGISTRY = EngineRegistry(build_engines_from_env())
        _start_idle_reaper(REGISTRY)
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
async def health() -> JSONResponse:
    report = _registry().health()
    fatal = any(e.get("state") == "fatal" for e in report["engines"].values())
    return JSONResponse(report, status_code=503 if fatal else 200)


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
    if not engine.loaded or not reg.health()["ready"]:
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
    except NothingToSpeak:
        # Validated unpronounceable input: an explicit no-audio outcome, not a fault.
        return Response(status_code=204)
    except EngineBusy as ex:
        raise HTTPException(status_code=429, detail=str(ex), headers={"Retry-After": "1"}) from ex
    except Exception as ex:  # noqa: BLE001 — boundary: map engine failure to 500
        logger.exception("synthesis failed for %s/%s", engine_name, voice)
        raise HTTPException(status_code=500, detail=f"synthesis failed: {ex}") from ex

    if first is None:
        # Completed without audio or error: nothing to say. An explicit 204, so clients can
        # tell it from a failed (empty/truncated) 200 stream.
        return Response(status_code=204)

    headers = {
        "X-Sample-Rate": str(dst_rate),
        "X-Channels": "1",
        "X-Engine": engine_name,
        "X-Voice": voice,
    }
    return ClosingStreamingResponse(response_body(iterator, first, encode), iterator.close,
                                    media_type="audio/pcm", headers=headers)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")),
                log_level="info")
