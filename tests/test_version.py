import json
from pathlib import Path

from scripts.version import compute_version

ROOT = Path(__file__).resolve().parent.parent


def test_major_minor_pinned_to_0_1():
    data = json.loads((ROOT / "version.json").read_text(encoding="utf-8"))
    assert data["major"] == 0
    assert data["minor"] == 1


def test_compute_version_uses_build_number():
    assert compute_version(build=0) == "0.1.0"
    assert compute_version(build=42) == "0.1.42"


def test_compute_version_reads_env(monkeypatch):
    monkeypatch.setenv("UNIVOICES_BUILD", "7")
    assert compute_version() == "0.1.7"
