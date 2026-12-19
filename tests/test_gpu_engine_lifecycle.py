import asyncio
import threading
import time

import numpy as np
import pytest

import app as app_module
from starlette.testclient import TestClient

from engines.base import EngineBusy, GpuEngine, NothingToSpeak, Persona, is_fatal_fault
from engines.echo_engine import EchoEngine
from engines.kokoro_engine import KokoroEngine
from engines.silero_engine import SileroEngine
from registry import EngineRegistry


class FakeModelEngine(GpuEngine):
    """GpuEngine over a fake model object; no torch, no downloads."""
    name = "fake"
    native_sample_rate = 24000

    def __init__(self, chunks=3, fail_at=None, fail_with=None, step_delay=0.0):
        self._init_idle()
        self._chunks, self._fail_at, self._fail_with = chunks, fail_at, fail_with
        self._step_delay = step_delay
        self._model = None
        self.inner_closed = 0
        self.inside = 0
        self.max_inside = 0
        self._initial_build()

    def _build(self) -> None:
        self._model = object()

    def _release(self) -> None:
        self._model = None

    def voices(self):
        return [Persona("v", "en", "female", default=True)]

    def _synth(self, text, voice, language):
        try:
            for i in range(self._chunks):
                if i == self._fail_at:
                    raise self._fail_with
                assert self._model is not None, "model evicted during synthesis"
                self.inside += 1
                self.max_inside = max(self.max_inside, self.inside)
                time.sleep(self._step_delay)
                self.inside -= 1
                yield np.ones(4, dtype=np.float32)
        finally:
            self.inner_closed += 1


def test_evict_is_refused_while_stream_is_paused():
    eng = FakeModelEngine()
    gen = eng.synth_stream("t", "v", None)
    next(gen)
    assert eng.evict() is False
    assert next(gen).size == 4  # model still there after the attempted eviction
    gen.close()
    assert eng.evict() is True
    assert eng.resident is False


def test_close_releases_lease_and_closes_inner():
    eng = FakeModelEngine()
    gen = eng.synth_stream("t", "v", None)
    next(gen)
    assert eng.state == "inference"
    gen.close()
    assert eng.inner_closed == 1
    assert eng.evict() is True


def test_error_releases_lease_and_touches_last_used():
    eng = FakeModelEngine(fail_at=1, fail_with=RuntimeError("boom"))
    eng._last_used -= 1000
    with pytest.raises(RuntimeError):
        list(eng.synth_stream("t", "v", None))
    assert eng.idle_seconds() < 5
    assert eng.evict() is True
    assert eng.state == "idle"


def test_reaper_skips_active_stream_even_when_last_used_is_old():
    eng = FakeModelEngine()
    gen = eng.synth_stream("t", "v", None)
    next(gen)
    eng._last_used -= 10_000
    app_module.IDLE_UNLOAD_SECONDS, saved = 60, app_module.IDLE_UNLOAD_SECONDS
    try:
        app_module._reap_once(EngineRegistry([eng]))
    finally:
        app_module.IDLE_UNLOAD_SECONDS = saved
    assert eng.resident is True
    gen.close()


def test_reaper_evicts_only_after_idle_and_rechecks_last_used():
    eng = FakeModelEngine()
    assert eng.evict_if_idle(60) is False  # freshly built: not idle yet
    eng._last_used -= 120
    assert eng.evict_if_idle(60) is True


def test_lease_survives_generator_advanced_from_different_threads():
    eng = FakeModelEngine(chunks=4)
    gen = eng.synth_stream("t", "v", None)
    results = []

    def advance():
        results.append(next(gen))

    for _ in range(3):
        t = threading.Thread(target=advance)
        t.start()
        t.join()
    assert len(results) == 3 and eng.evict() is False
    closer = threading.Thread(target=gen.close)
    closer.start()
    closer.join()
    assert eng.evict() is True


def test_concurrent_streams_do_not_overlap_model_computation():
    eng = FakeModelEngine(chunks=3, step_delay=0.03)
    rejected = []

    def run():
        try:
            list(eng.synth_stream("t", "v", None))
        except EngineBusy:
            rejected.append(True)

    threads = [threading.Thread(target=run) for _ in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert eng.max_inside == 1
    assert rejected


def _request(**kw):
    return app_module.SynthRequest(engine="fake", voice="v", text="hello", **kw)


def _serve(eng):
    app_module.REGISTRY = EngineRegistry([eng])


def test_first_chunk_failure_is_http_500_and_releases_lease():
    eng = FakeModelEngine(fail_at=0, fail_with=RuntimeError("first"))
    _serve(eng)
    with pytest.raises(app_module.HTTPException) as info:
        app_module.synthesize_stream(_request())
    assert info.value.status_code == 500
    assert eng.evict() is True


def test_midstream_failure_aborts_instead_of_normal_eof():
    eng = FakeModelEngine(fail_at=1, fail_with=RuntimeError("mid"))
    _serve(eng)
    resp = app_module.synthesize_stream(_request())

    async def drain():
        return [part async for part in resp.body_iterator]

    with pytest.raises(RuntimeError, match="mid"):
        asyncio.run(drain())
    assert eng.inner_closed == 1
    assert eng.evict() is True


def test_client_disconnect_closes_engine_generator_and_releases_lease():
    eng = FakeModelEngine(chunks=5)
    _serve(eng)
    resp = app_module.synthesize_stream(_request())

    async def read_one_then_disconnect():
        it = resp.body_iterator
        await anext(it)
        await it.aclose()

    asyncio.run(read_one_then_disconnect())
    assert eng.inner_closed == 1
    assert eng.evict() is True


class FakeSileroModel:
    def __init__(self, error=None):
        self.error = error

    def apply_tts(self, text, speaker, sample_rate):
        if self.error:
            raise self.error
        return np.zeros(8, dtype=np.float32)


def _silero(error=None):
    eng = SileroEngine.__new__(SileroEngine)
    eng._init_idle()
    eng._model = FakeSileroModel(error)
    eng._available = eng._resident = True
    return eng


def test_silero_cuda_fault_propagates_and_marks_engine_fatal():
    eng = _silero(RuntimeError("CUDA error: an illegal memory access was encountered"))
    with pytest.raises(RuntimeError, match="CUDA"):
        list(eng.synth_stream("Привет", "kseniya", "ru"))
    assert eng.state == "fatal" and eng.loaded is False


def test_silero_unexpected_runtime_error_propagates_without_fatal():
    eng = _silero(RuntimeError("something odd"))
    with pytest.raises(RuntimeError):
        list(eng.synth_stream("Привет", "kseniya", "ru"))
    assert eng.state == "available"


@pytest.mark.parametrize("make,text", [
    (lambda: _silero(ValueError("too long")), "Привет"),
    (lambda: _silero(), "Hello"),
    (lambda: _silero(), "!?... — 、"),
    (lambda: FakeModelEngine(), "...!?"),
])
def test_validated_unpronounceable_input_is_an_explicit_nothing_to_speak(make, text):
    eng = make()
    with pytest.raises(NothingToSpeak):
        list(eng.synth_stream(text, "kseniya" if isinstance(eng, SileroEngine) else "v", "ru"))
    assert eng.state in ("available", "idle") and eng.health_info()["lastError"] is None


def test_api_answers_204_for_every_validated_no_audio_outcome(client_empty):
    for text, voice in (("Hello", "kseniya"), ("?!.", "kseniya")):
        app_module.REGISTRY = EngineRegistry([_silero()])
        r = TestClient(app_module.app).post("/v1/synthesize/stream",
                                            json={"engine": "silero-v5-russian", "voice": voice, "text": text})
        assert r.status_code == 204 and r.content == b""
    app_module.REGISTRY = EngineRegistry([_silero(ValueError("too long"))])
    r = TestClient(app_module.app).post("/v1/synthesize/stream",
                                        json={"engine": "silero-v5-russian", "voice": "kseniya", "text": "Привет"})
    assert r.status_code == 204
    app_module.REGISTRY = EngineRegistry([EchoEngine(empty=True)])
    r = TestClient(app_module.app).post("/v1/synthesize/stream",
                                        json={"engine": "echo", "voice": "e_fem", "text": "abc"})
    assert r.status_code == 204 and r.content == b""


def test_oom_is_not_permanent_and_engine_keeps_serving():
    eng = _silero(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
    with pytest.raises(RuntimeError):
        list(eng.synth_stream("Привет", "kseniya", "ru"))
    assert eng.state == "available" and eng.loaded is True
    eng._model = FakeSileroModel()
    assert len(list(eng.synth_stream("Привет", "kseniya", "ru"))) == 1


def test_health_distinguishes_idle_and_fatal(client):
    idle = FakeModelEngine()
    idle.evict()
    fatal = _silero(RuntimeError("cuDNN error: CUDNN_STATUS_INTERNAL_ERROR"))
    with pytest.raises(RuntimeError):
        list(fatal.synth_stream("Привет", "kseniya", "ru"))
    app_module.REGISTRY = EngineRegistry([idle, fatal])
    r = client.get("/health")
    engines = r.json()["engines"]
    assert r.status_code == 503 and r.json()["ready"] is False
    assert engines["fake"]["state"] == "idle" and engines["fake"]["loaded"] is True
    assert engines[fatal.name]["state"] == "fatal"
    assert "cuDNN" in engines[fatal.name]["lastError"]


def test_health_is_503_when_only_fatal_engines_remain(client):
    fatal = _silero(RuntimeError("CUDA error: device-side assert triggered"))
    with pytest.raises(RuntimeError):
        list(fatal.synth_stream("Привет", "kseniya", "ru"))
    app_module.REGISTRY = EngineRegistry([fatal])
    assert client.get("/health").status_code == 503
    r = client.post("/v1/synthesize/stream",
                    json={"engine": fatal.name, "voice": "kseniya", "text": "Привет"})
    assert r.status_code == 503


@pytest.mark.parametrize("message", [
    "CUDA error: CUBLAS_STATUS_ALLOC_FAILED",
    "cuDNN error: CUDNN_STATUS_NOT_INITIALIZED",
    "CUDA error: cudaErrorMemoryAllocation",
])
def test_allocation_errors_are_not_sticky_fatal(message):
    assert is_fatal_fault(RuntimeError(message)) is False


def test_wrapped_silero_cuda_context_fault_is_detected():
    try:
        raise RuntimeError("CUDA error: illegal memory access")
    except RuntimeError as cause:
        wrapped = Exception("Model couldn't generate your text, probably it's too long")
        wrapped.__context__ = cause
    assert is_fatal_fault(wrapped) is True


def test_unknown_cuda_error_is_not_assumed_to_poison_the_context():
    assert is_fatal_fault(RuntimeError("CUDA unsupported operation")) is False


def test_another_stream_is_rejected_without_waiting_while_model_is_leased():
    eng = FakeModelEngine()
    _serve(eng)
    first = eng.synth_stream("first", "v", None)
    next(first)
    try:
        with pytest.raises(app_module.HTTPException) as caught:
            app_module.synthesize_stream(_request())
        assert caught.value.status_code == 429
    finally:
        first.close()


@pytest.mark.parametrize("failed_message", ["http.response.start", "http.response.body"])
def test_real_asgi_disconnect_closes_a_primed_engine_even_before_body_starts(failed_message, monkeypatch):
    from starlette.requests import ClientDisconnect

    eng = FakeModelEngine()
    retained = []
    synth = eng.synth_stream

    def retain(*args):
        generator = synth(*args)
        retained.append(generator)
        return generator

    monkeypatch.setattr(eng, "synth_stream", retain)
    _serve(eng)
    response = app_module.synthesize_stream(_request())

    async def disconnected():
        async def receive():
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == failed_message:
                raise OSError("client closed")

        scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
        with pytest.raises(ClientDisconnect):
            await response(scope, receive, send)

    asyncio.run(disconnected())
    assert eng.inner_closed == 1
    assert eng.evict() is True


class FakeKokoroPipeline:
    def __init__(self, segments):
        self.segments = segments

    def __call__(self, text, voice):
        return iter(self.segments)


def _kokoro(segments):
    eng = KokoroEngine.__new__(KokoroEngine)
    eng._init_idle()
    eng._pipelines = {"a": FakeKokoroPipeline(segments)}
    eng._KPipeline = None
    eng._available = eng._resident = True
    return eng


@pytest.mark.parametrize("segments", [[], [("g", "", np.zeros(0, dtype=np.float32))]])
def test_kokoro_text_the_g2p_cannot_speak_is_204_not_an_empty_200(segments):
    # Real case: letters pass the character check but KPipeline yields no audio (or only empty segments).
    app_module.REGISTRY = EngineRegistry([_kokoro(segments)])
    r = TestClient(app_module.app).post("/v1/synthesize/stream",
                                        json={"engine": "kokoro", "voice": "af_heart", "text": "ハロー"})
    assert r.status_code == 204 and r.content == b""


def test_kokoro_real_audio_still_streams_200():
    app_module.REGISTRY = EngineRegistry([_kokoro([("g", "p", np.ones(240, dtype=np.float32) * 0.1)])])
    r = TestClient(app_module.app).post("/v1/synthesize/stream",
                                        json={"engine": "kokoro", "voice": "af_heart", "text": "Hello"})
    assert r.status_code == 200 and len(r.content) > 0
