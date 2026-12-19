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
