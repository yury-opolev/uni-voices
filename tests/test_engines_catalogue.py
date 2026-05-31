"""GPU-free tests of the real engines' persona catalogues.

These import only the pure persona lists (torch is imported lazily inside the
engine constructors, never at module import), so they run with no GPU/models.
"""
from engines.kokoro_engine import KOKORO_PERSONAS
from engines.roest_engine import ROEST_PERSONAS
from engines.silero_engine import SILERO_PERSONAS


def _check(personas, language, name):
    assert personas, f"{name} has no personas"
    assert all(p.language == language for p in personas), f"{name} wrong language"
    genders = {p.gender for p in personas}
    assert genders <= {"male", "female"}
    # at least one default per gender present so (language, gender) always resolves
    for gender in genders:
        assert any(p.gender == gender and p.default for p in personas), \
            f"{name} missing default {gender} persona"


def test_kokoro_personas():
    _check(KOKORO_PERSONAS, "en", "kokoro")


def test_roest_personas():
    _check(ROEST_PERSONAS, "da", "roest-da")


def test_silero_personas():
    _check(SILERO_PERSONAS, "ru", "silero-v5-russian")
