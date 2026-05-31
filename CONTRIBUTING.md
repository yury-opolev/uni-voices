# Contributing to uni-voices

## Quick start (no GPU needed)

```bash
git clone https://github.com/yury-opolev/uni-voices.git
cd uni-voices
python -m venv .venv
# Windows:
.venv/Scripts/python -m pip install -r requirements-dev.txt
.venv/Scripts/python -m pytest -q
# Linux/macOS: use .venv/bin/python
```

The test suite uses a deterministic in-process `EchoEngine`, so it runs with no
GPU and no model downloads. You can develop and test the whole API surface
(catalogue, resolver, streaming, error handling) this way.

Run the server locally (echo only, GPU-free) by injecting the echo registry, or
run the real engines in Docker (see below).

## Project layout

```
app.py                 FastAPI transport (endpoints, streaming, error mapping)
registry.py            EngineRegistry: catalogue + (language,gender) resolver
engines/
  base.py              TtsEngine Protocol, Persona, audio helpers
  echo_engine.py       deterministic GPU-free engine (tests)
  kokoro_engine.py     Kokoro (GPU)            [Phase B]
  roest_engine.py      Røst/Danish (GPU)       [Phase B]
  silero_engine.py     Silero/Russian (GPU)    [Phase B]
tests/                 pytest (GPU-free)
scripts/version.py     semantic version: 0.1.<build>
docs/                  architecture.md, api.md
Dockerfile             one CUDA base for all engines
```

## How to add a TTS engine

1. Create `engines/<name>_engine.py` implementing the `TtsEngine` Protocol
   (`name`, `native_sample_rate`, `loaded`, `voices() -> list[Persona]`,
   `synth_stream(text, voice, language) -> Iterator[np.ndarray]` yielding mono
   float32 in [-1, 1]).
2. Register it in `app._startup()`.
3. Add personas with correct `language`/`gender`/`default` so the catalogue and
   resolver pick them up automatically.

No changes to `app.py` endpoints or `registry.py` are needed — the registry and
API depend only on the Protocol.

## Engineering standards

- **TDD / red-green:** write a failing test first, make it pass, refactor. The
  GPU-free `EchoEngine` lets you test transport + registry without models.
- **Loose coupling:** engines never import the registry or FastAPI; the registry
  never imports FastAPI; the API depends on the `TtsEngine` Protocol only.
- **Unit test coverage:** registry catalogue/resolver, every endpoint, and all
  error paths are covered with the echo engine. Real engines get a host-side
  smoke test (GPU) plus their pure helpers unit-tested.
- **Code review:** changes go through review before merge (Cortex uses the
  superpowers code-review workflow).

## Versioning & releases

- `version.json` pins `major.minor` (currently `0.1`).
- The build number bumps automatically per CI run; `python scripts/version.py
  --build <n>` prints `0.1.<n>`.
- Pushing to `main` (or a `v*` tag) builds and publishes
  `ghcr.io/yury-opolev/uni-voices:0.1.<build>` (+ `0.1`, `latest`) via
  `.github/workflows/release.yml`.

## Build & run the image

```bash
docker build -t uni-voices:dev .
docker run --rm --gpus all -p 127.0.0.1:8000:8000 uni-voices:dev
curl http://127.0.0.1:8000/health
```
