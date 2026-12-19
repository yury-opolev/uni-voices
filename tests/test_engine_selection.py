import sys
import types

import pytest
from starlette.testclient import TestClient

import app as app_module
from engine_selection import ALL_ENGINES, build_engines, parse_selection
from engines.base import Persona

MODULES = {
    "kokoro": ("engines.kokoro_engine", "KokoroEngine", "en"),
    "roest-da": ("engines.roest_engine", "RoestEngine", "da"),
    "silero-v5-russian": ("engines.silero_engine", "SileroEngine", "ru"),
}


def fake_class(engine_name, language, constructed):
    class Fake:
        loaded = True
        native_sample_rate = 24000
        name = engine_name

        def __init__(self):
            constructed.append(engine_name)

        def voices(self):
            return [Persona(id=f"{engine_name}-v", language=language,
                            gender="female", default=True, description="fake")]

    return Fake


def install_fakes(monkeypatch, constructed):
    for name, (module, cls_name, language) in MODULES.items():
        fake_module = types.ModuleType(module)
        setattr(fake_module, cls_name, fake_class(name, language, constructed))
        monkeypatch.setitem(sys.modules, module, fake_module)


def test_unset_selection_keeps_all_engines(monkeypatch):
    constructed = []
    install_fakes(monkeypatch, constructed)
    engines = build_engines(None)
    assert [e.name for e in engines] == list(ALL_ENGINES)
    assert constructed == list(ALL_ENGINES)


def test_selection_constructs_and_imports_only_selected_engines(monkeypatch):
    constructed = []
    install_fakes(monkeypatch, constructed)
    monkeypatch.delitem(sys.modules, "engines.roest_engine")
    monkeypatch.setattr(sys, "meta_path", [_Forbid("engines.roest_engine"), *sys.meta_path])
    engines = build_engines(" kokoro , silero-v5-russian ")
    assert [e.name for e in engines] == ["kokoro", "silero-v5-russian"]
    assert constructed == ["kokoro", "silero-v5-russian"]


class _Forbid:
    def __init__(self, name):
        self.name = name

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.name:
            raise AssertionError(f"{fullname} must not be imported")
        return None


@pytest.mark.parametrize("raw", ["", "   ", "kokoro,", ",", "kokoro,,silero-v5-russian",
                                 "kokoro,piper", "KOKORO", "kokoro,kokoro"])
def test_invalid_selection_fails_loudly(raw):
    with pytest.raises(ValueError, match="UNIVOICES_ENGINES"):
        parse_selection(raw)


def test_lifespan_uses_env_selection_and_health_lists_only_selected(monkeypatch):
    constructed = []
    install_fakes(monkeypatch, constructed)
    monkeypatch.setenv("UNIVOICES_ENGINES", "kokoro,silero-v5-russian")
    monkeypatch.setattr(app_module, "REGISTRY", None)
    monkeypatch.setattr(app_module, "IDLE_UNLOAD_SECONDS", 0)
    with TestClient(app_module.app) as client:
        health = client.get("/health").json()
        assert sorted(health["engines"]) == ["kokoro", "silero-v5-russian"]
        assert {v["language"] for v in client.get("/voices").json()} == {"en", "ru"}
        assert {x["language"] for x in client.get("/languages").json()} == {"en", "ru"}
    assert "roest-da" not in constructed


def test_lifespan_rejects_unknown_engine(monkeypatch):
    install_fakes(monkeypatch, [])
    monkeypatch.setenv("UNIVOICES_ENGINES", "piper")
    monkeypatch.setattr(app_module, "REGISTRY", None)
    with pytest.raises(ValueError, match="piper"):
        with TestClient(app_module.app):
            pass
