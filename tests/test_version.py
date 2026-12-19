import json
from pathlib import Path

from scripts.version import compute_version, _parse_baseline

ROOT = Path(__file__).resolve().parent.parent


def test_version_json_is_full_xyz_string():
    data = json.loads((ROOT / "version.json").read_text(encoding="utf-8"))
    # version.json carries the full x.y.z baseline as a single string.
    assert data["version"].count(".") == 2
    major, minor, _ = _parse_baseline()
    assert (major, minor) == (0, 1)


def test_compute_version_bumps_last_component_with_build():
    assert compute_version(build=0) == "0.1.0"
    assert compute_version(build=42) == "0.1.42"


def test_compute_version_reads_env_build(monkeypatch):
    monkeypatch.setenv("UNIVOICES_BUILD", "7")
    assert compute_version() == "0.1.7"


def test_compute_version_falls_back_to_baseline_z(monkeypatch):
    monkeypatch.delenv("UNIVOICES_BUILD", raising=False)
    expected = json.loads((ROOT / "version.json").read_text(encoding="utf-8"))["version"]
    assert compute_version() == expected
