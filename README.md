# uni-voices

A single GPU Docker image that serves **all our TTS engines** (Kokoro, Røst/Danish,
Silero) behind **one streaming HTTP API**, on one unified CUDA runtime. The caller
picks the engine + voice explicitly, **or** picks a `(language, gender)` and the
service resolves the persona. Output is canonical **48 kHz mono signed-16-bit PCM**,
streamed as it is generated (sentence-by-sentence: one sentence per request).

Consumed by [Cortex](https://github.com/) as a git submodule (`lib/uni-voices`)
plus a docker-compose service; Cortex talks to it over loopback HTTP.

## API

- `GET /health` — service liveness + per-engine readiness.
- `GET /voices` (`?engine=&language=&gender=`) — persona catalogue
  (`id, engine, language, gender, default, description`).
- `GET /languages` — supported languages with available genders + default gender.
- `POST /v1/synthesize/stream` — the generate endpoint. Body:
  ```json
  {"engine":"kokoro","voice":"af_heart","text":"<sentence>","sampleRate":48000}
  ```
  or resolve by language + persona/gender:
  ```json
  {"language":"en","gender":"female","text":"<sentence>"}
  ```
  Returns chunked `audio/pcm` (LE int16 mono) with `X-Sample-Rate`, `X-Channels`,
  and the resolved `X-Engine` / `X-Voice` headers.

## Develop / test (no GPU)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt   # Windows
# .venv/bin/python on Linux/macOS
.venv/Scripts/python -m pytest -q
```

The test suite uses a deterministic in-process `EchoEngine`, so it needs no GPU or
model weights.

## Build the image

```bash
docker build -t uni-voices:dev .
docker run --rm --gpus all -p 127.0.0.1:8000:8000 uni-voices:dev
```

## Releases

Pushing a `v*` tag builds and publishes the image to GHCR
(`ghcr.io/<owner>/uni-voices:<tag>` + `:latest`) via `.github/workflows/release.yml`.
Consumers pin a release tag in their compose file.
