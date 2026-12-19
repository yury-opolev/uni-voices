import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def copied_sources() -> set[str]:
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8").replace("\\\n", " ")
    sources: set[str] = set()
    for line in text.splitlines():
        match = re.match(r"\s*COPY\s+(.*)", line, re.IGNORECASE)
        if not match:
            continue
        args = [a for a in match.group(1).split() if not a.startswith("--")]
        sources.update(a.strip("./").rstrip("/") or "." for a in args[:-1])
    return sources


def test_image_copies_every_runtime_module_and_package():
    copied = copied_sources()
    modules = {p.name for p in ROOT.glob("*.py")}
    packages = {p.parent.name for p in ROOT.glob("*/__init__.py") if p.parent.name != "tests"}
    missing = sorted((modules | packages) - copied)
    assert not missing, f"Dockerfile COPY omits runtime code: {missing}"


def test_app_imports_resolve_to_copied_modules():
    copied = copied_sources()
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    local = {p.stem for p in ROOT.glob("*.py")}
    imported = set(re.findall(r"^\s*(?:from|import)\s+(\w+)", source, re.MULTILINE))
    needed = {f"{name}.py" for name in imported & local if name != "app"}
    needed |= {f"{name}.py" for name in re.findall(r"from (\w+) import", source) if name in local}
    assert needed <= copied, f"app.py imports modules the image lacks: {sorted(needed - copied)}"


def _instructions():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8").replace("\\\n", " ")
    return [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def test_runtime_is_offline_only_after_the_single_build_time_prefetch():
    lines = _instructions()
    prefetch = [i for i, line in enumerate(lines) if "scripts/prefetch_models.py" in line and line.startswith("RUN")]
    offline = [i for i, line in enumerate(lines) if line.startswith("ENV") and "HF_HUB_OFFLINE=1" in line]
    assert len(prefetch) == 1, "weights must be baked exactly once (image footprint)"
    assert len(offline) == 1 and offline[0] > prefetch[0], "HF_HUB_OFFLINE=1 must follow the prefetch"
    assert not any("HF_HUB_OFFLINE" in line for line in lines[: prefetch[0] + 1])
    assert not any(line.startswith("RUN") and "snapshot_download" in line for line in lines)


def test_prefetch_pins_kokoro_and_verifies_the_resolved_revision():
    source = (ROOT / "scripts" / "prefetch_models.py").read_text(encoding="utf-8")
    assert "revision=KOKORO_REVISION" in source and "refs" in source


def test_uvicorn_graceful_shutdown_is_bounded():
    cmd = next(line for line in _instructions() if line.startswith("CMD"))
    assert "--timeout-graceful-shutdown" in cmd and cmd.split("--timeout-graceful-shutdown")[1].split("\"")[2] == "5"
