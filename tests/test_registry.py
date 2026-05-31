import numpy as np
import pytest

from engines.base import to_pcm16, resample_f32
from engines.echo_engine import EchoEngine
from registry import EngineRegistry, UnknownEngine, UnsupportedLanguage


def test_to_pcm16_roundtrip():
    out = to_pcm16(np.array([0.0, 1.0, -1.0], dtype=np.float32))
    assert out == (0).to_bytes(2, "little", signed=True) + \
        (32767).to_bytes(2, "little", signed=True) + \
        (-32767).to_bytes(2, "little", signed=True)


def test_resample_identity_and_length():
    x = np.ones(100, dtype=np.float32)
    assert resample_f32(x, 24000, 24000).size == 100
    assert resample_f32(x, 24000, 48000).size == 200


def test_echo_engine_streams_two_chunks():
    eng = EchoEngine()
    chunks = list(eng.synth_stream("abc", "e_fem", "en"))
    assert len(chunks) == 2
    assert all(c.dtype == np.float32 for c in chunks)


def _registry():
    return EngineRegistry([EchoEngine()])


def test_languages_catalogue():
    langs = _registry().languages()
    en = next(l for l in langs if l["language"] == "en")
    assert set(en["genders"]) == {"male", "female"}
    assert en["engines"] == ["echo"]
    assert en["defaultGender"] in ("male", "female")


def test_voices_catalogue_and_filter():
    reg = _registry()
    assert {v["id"] for v in reg.voices()} == {"e_fem", "e_male"}
    assert all(v["language"] == "en" for v in reg.voices(language="en"))
    assert {v["id"] for v in reg.voices(gender="male")} == {"e_male"}


def test_resolve_by_language_and_gender():
    reg = _registry()
    assert reg.resolve(language="en", gender="male") == ("echo", "e_male")
    engine, voice = reg.resolve(language="en", gender=None)
    assert engine == "echo" and voice in ("e_fem", "e_male")


def test_resolve_unsupported_language_raises():
    with pytest.raises(UnsupportedLanguage):
        _registry().resolve(language="zz", gender=None)


def test_get_engine_unknown_raises():
    with pytest.raises(UnknownEngine):
        _registry().get("nope")
