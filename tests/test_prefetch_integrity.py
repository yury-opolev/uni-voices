import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scripts import prefetch_models


def fake_silero(monkeypatch, folder, data):
    model = folder / "snakers4_silero-models_master" / "src" / "silero" / "model" / "v4_ru.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(data)
    hub = SimpleNamespace(load=lambda **kwargs: object(), get_dir=lambda: str(folder))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(hub=hub))
    return model


def test_silero_prefetch_rejects_weights_different_from_quality_baseline(monkeypatch, tmp_path):
    fake_silero(monkeypatch, tmp_path, b"unexpected weights")
    with pytest.raises(ValueError, match="Silero"):
        prefetch_models.prefetch_silero()


def test_silero_prefetch_accepts_verified_baseline_bytes(monkeypatch, tmp_path):
    fake_silero(monkeypatch, tmp_path, b"verified")
    monkeypatch.setattr(prefetch_models, "SILERO_SHA256",
                        hashlib.sha256(b"verified").hexdigest(), raising=False)
    prefetch_models.prefetch_silero()


def test_kokoro_prefetch_uses_an_explicit_quality_baseline_revision(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        SimpleNamespace(snapshot_download=lambda *args, **kwargs: calls.append(kwargs)))
    monkeypatch.setitem(sys.modules, "kokoro", SimpleNamespace(KPipeline=lambda **kwargs: object()))
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    ref = tmp_path / "hub" / "models--hexgrad--Kokoro-82M" / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text("f3ff3571791e39611d31c381e3a41a3af07b4987", encoding="utf-8")
    prefetch_models.prefetch_kokoro()
    assert calls[0].get("revision") == ref.read_text()
