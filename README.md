# uni-voices

A single GPU Docker image that serves **all our TTS engines** (Kokoro, Røst/Danish,
Silero) behind **one streaming HTTP API**, on one unified CUDA runtime. The caller
picks the engine + voice explicitly, **or** picks a `(language, gender)` and the
service resolves the persona. Output is canonical **48 kHz mono signed-16-bit PCM**,
streamed as it is generated (sentence-by-sentence: one sentence per request).

Consumed by [Cortex](https://github.com/) as a git submodule (`lib/uni-voices`)
plus a docker-compose service; Cortex talks to it over loopback HTTP.

## Source quality

CI and image publishing enforce inclusive limits: complexity **15**, function
code lines **80**, class code lines **500**, declared parameters **6**. Under
`tests/`, only size and parameter limits double to **160/1000/12**.

Run `python scripts/source_quality.py check` locally; use `report --report report.json`
to inventory every Python source. Parsing/tokenization excludes comments, blank
lines and docstrings. Multiline literal lines count. Complexity is one plus
conditionals, loops, exception handlers, assertions, Boolean alternatives,
comprehension generators/filters and nondefault match cases/guards. Nested
functions/lambdas are measured separately. Implicit method `self`/`cls` is not a
declared input; static-method parameters and variadics count.

The standard-library checker is vendored identically in both speech repositories
so each independent CI can run offline without cross-repository credentials.
It never imports speech engines, loads models or needs a GPU.
`quality/baseline.json` allows only existing violations at their recorded values.
PR CI rejects additional/increased allowances. Reduce allowances after refactoring
with `python scripts/source_quality.py ratchet`; `create-baseline` is bootstrap-only
and refuses overwriting. Run checker regressions with
`python -m unittest discover -s tests -p test_source_quality.py`.

## API

Each engine admits one live synthesis stream; another request to the same engine
fails promptly with 429 and `Retry-After` rather than waiting in the shared worker
pool. Other engines can serve independently. A stream holds a model-residency lease
until normal completion, error or disconnect; idle eviction rechecks that lease
and idleness atomically. No thread-owned lock is held across streaming yields.

Operational model failures propagate instead of silently becoming empty audio.
Known sticky CUDA-context failures make process health return 503, even if another
engine has not encountered the poisoned context yet. Allocation failures are not
sticky fatal state. First-chunk errors remain HTTP failures; mid-stream failures
abort the response. Response cleanup closes primed generators even if headers
cannot be sent. Existing model weights, voices, precision and PCM remain unchanged.

Runtime dependency versions match the inspected serving image. Build-time prefetch
pins the public Kokoro model revision and checks the Russian Silero weight hash
against that baseline; a changed model fails the build instead of silently shipping.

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

### Engine selection

`UNIVOICES_ENGINES` is a comma-separated list of engines to import and construct
(`kokoro`, `roest-da`, `silero-v5-russian`). Unset keeps all three. An empty,
blank-item, duplicate or unknown value fails startup. `/health`, `/voices` and
`/languages` only report the selected engines (e.g. `kokoro,silero-v5-russian`
serves English and Russian and never loads the Danish engine).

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
