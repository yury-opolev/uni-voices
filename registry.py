from __future__ import annotations
from engines.base import Persona, TtsEngine


class UnknownEngine(KeyError):
    ...


class UnknownVoice(KeyError):
    ...


class UnsupportedLanguage(KeyError):
    ...


class EngineRegistry:
    """Holds the loaded engines, builds the /voices + /languages catalogue, and
    resolves (language, gender) -> (engine, voice) for the synthesize resolve-mode.
    """

    def __init__(self, engines: list[TtsEngine]):
        self._engines = {e.name: e for e in engines}

    def get(self, name: str) -> TtsEngine:
        if name not in self._engines:
            raise UnknownEngine(name)
        return self._engines[name]

    def all(self) -> list[TtsEngine]:
        return list(self._engines.values())

    def health(self) -> dict:
        engines = {}
        for e in self._engines.values():
            info = e.health_info() if hasattr(e, "health_info") else {
                "state": "available" if e.loaded else "unavailable"}
            engines[e.name] = {
                "loaded": bool(e.loaded),
                "resident": bool(getattr(e, "resident", e.loaded)),
                "device": getattr(e, "device", "unknown"),
                "nativeSampleRate": e.native_sample_rate,
                **info,
            }
        fatal = any(v["state"] == "fatal" for v in engines.values())
        return {"ready": not fatal and any(v["loaded"] for v in engines.values()), "engines": engines}

    def _all_personas(self) -> list[tuple[str, Persona]]:
        return [(e.name, p) for e in self._engines.values() for p in e.voices()]

    def voices(self, engine: str | None = None, language: str | None = None,
               gender: str | None = None) -> list[dict]:
        out = []
        for ename, p in self._all_personas():
            if engine and ename != engine:
                continue
            if language and p.language != language:
                continue
            if gender and p.gender != gender:
                continue
            out.append({"id": p.id, "engine": ename, "language": p.language,
                        "gender": p.gender, "default": p.default,
                        "description": p.description})
        return out

    def languages(self) -> list[dict]:
        by_lang: dict[str, dict] = {}
        for ename, p in self._all_personas():
            entry = by_lang.setdefault(
                p.language, {"language": p.language, "engines": [], "genders": [],
                             "defaultGender": None})
            if ename not in entry["engines"]:
                entry["engines"].append(ename)
            if p.gender not in entry["genders"]:
                entry["genders"].append(p.gender)
            if p.default and entry["defaultGender"] is None:
                entry["defaultGender"] = p.gender
        for entry in by_lang.values():
            if entry["defaultGender"] is None and entry["genders"]:
                entry["defaultGender"] = entry["genders"][0]
        return list(by_lang.values())

    def resolve(self, language: str, gender: str | None) -> tuple[str, str]:
        """(language, gender) -> (engine, voice). Falls back to the default gender."""
        candidates = [(e, p) for (e, p) in self._all_personas() if p.language == language]
        if not candidates:
            raise UnsupportedLanguage(language)
        want_gender = gender
        if want_gender is None:
            langs = {l["language"]: l for l in self.languages()}
            want_gender = langs[language]["defaultGender"]
        for pred in (
            lambda e, p: p.gender == want_gender and p.default,
            lambda e, p: p.gender == want_gender,
            lambda e, p: p.default,
            lambda e, p: True,
        ):
            for e, p in candidates:
                if pred(e, p):
                    return (e, p.id)
        raise UnsupportedLanguage(language)  # unreachable (candidates non-empty)

    def resolve_explicit(self, engine: str, voice: str) -> tuple[str, str]:
        eng = self.get(engine)
        if voice not in {p.id for p in eng.voices()}:
            raise UnknownVoice(f"{engine}:{voice}")
        return (engine, voice)
