from __future__ import annotations
import importlib
import os

SELECTION_ENV = "UNIVOICES_ENGINES"

# name -> (module, class); modules are imported only when selected so an
# unselected engine's heavy dependencies (torch, chatterbox) never load.
_ENGINE_CLASSES = {
    "kokoro": ("engines.kokoro_engine", "KokoroEngine"),
    "roest-da": ("engines.roest_engine", "RoestEngine"),
    "silero-v5-russian": ("engines.silero_engine", "SileroEngine"),
}
ALL_ENGINES = tuple(_ENGINE_CLASSES)


def parse_selection(raw: str | None) -> list[str]:
    """Unset keeps every engine; any explicit value must be a clean list of known names."""
    if raw is None:
        return list(ALL_ENGINES)
    names = [part.strip() for part in raw.split(",")]
    if any(not name for name in names):
        raise ValueError(f"{SELECTION_ENV} must be a comma-separated list of engine names, "
                         f"got {raw!r}; valid: {', '.join(ALL_ENGINES)}")
    unknown = [n for n in names if n not in _ENGINE_CLASSES]
    if unknown:
        raise ValueError(f"{SELECTION_ENV} contains unknown engine(s) {', '.join(unknown)}; "
                         f"valid: {', '.join(ALL_ENGINES)}")
    if len(set(names)) != len(names):
        raise ValueError(f"{SELECTION_ENV} contains duplicate engines: {raw!r}")
    return names


def build_engines(raw: str | None = None) -> list:
    engines = []
    for name in parse_selection(raw):
        module, cls = _ENGINE_CLASSES[name]
        engines.append(getattr(importlib.import_module(module), cls)())
    return engines


def build_engines_from_env() -> list:
    return build_engines(os.environ.get(SELECTION_ENV))
