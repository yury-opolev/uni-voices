import hashlib
import sys
from types import SimpleNamespace

import pytest

from engines.silero_engine import SileroEngine
from scripts import prefetch_models


class Hub:
    def __init__(self, folder):
        self.folder = folder
        self.loads = []

    def get_dir(self):
        return str(self.folder)

    def load(self, **kwargs):
        self.loads.append(kwargs)
        return SimpleNamespace(to=lambda device: None), None


def baked(tmp_path, data=b"verified"):
    model = tmp_path / "snakers4_silero-models_master" / "src" / "silero" / "model" / "v4_ru.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(data)
    return model


def runtime(monkeypatch, tmp_path):
    hub = Hub(tmp_path)
    torch = SimpleNamespace(hub=hub, cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch)
    return hub


def build():
    engine = SileroEngine.__new__(SileroEngine)
    engine._build()


def test_runtime_loads_the_verified_baked_checkout_locally_never_from_github(monkeypatch, tmp_path):
    monkeypatch.setattr("engines.silero_engine.SILERO_SHA256", hashlib.sha256(b"verified").hexdigest(), raising=False)
    baked(tmp_path)
    hub = runtime(monkeypatch, tmp_path)
    build()
    (call,) = hub.loads
    assert call["source"] == "local"
    assert call["repo_or_dir"] == str(tmp_path / "snakers4_silero-models_master")
    assert "snakers4/silero-models" not in call.values()


@pytest.mark.parametrize("data", [b"tampered weights", None])
def test_runtime_refuses_missing_or_unverified_weights_without_any_download(monkeypatch, tmp_path, data):
    monkeypatch.setattr("engines.silero_engine.SILERO_SHA256", hashlib.sha256(b"verified").hexdigest(), raising=False)
    if data is not None:
        baked(tmp_path, data)
    hub = runtime(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="Silero"):
        build()
    assert hub.loads == []


def test_runtime_and_build_time_pins_are_the_same_checksum():
    from engines import silero_engine
    assert silero_engine.SILERO_SHA256 == prefetch_models.SILERO_SHA256