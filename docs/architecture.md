# uni-voices — Architecture

## Purpose

One GPU Docker image that serves **all TTS engines** behind **one streaming HTTP
API**, on a single unified CUDA runtime. Callers pick the engine + voice
explicitly, or pick a `(language, gender)` and the service resolves the persona.
Output is always canonical **48 kHz mono signed-16-bit little-endian PCM**,
streamed as it is generated.

It exists so consumers (e.g. the Cortex Bridge) never run GPU inference
in-process: a model hang or crash is isolated to this container, behind an HTTP
timeout, instead of taking the host process down.

## Components (loosely coupled, each independently testable)

```
                 ┌──────────────────────── app.py (FastAPI transport) ───────────────────┐
HTTP client ───▶ │  /health   /voices   /languages   /v1/synthesize/stream               │
                 │     │          │          │                 │                          │
                 │     └──────────┴──────────┴─────────────────┘                          │
                 │                         │ delegates to                                 │
                 │                   registry.py (EngineRegistry)                         │
                 │       catalogue (/voices, /languages) + resolver (lang,gender)         │
                 │                         │ holds                                        │
                 │     ┌───────────────────┼───────────────────┐                         │
                 │  KokoroEngine       RoestEngine         SileroEngine   (engines/*)     │
                 │  (TtsEngine)        (TtsEngine)         (TtsEngine)                     │
                 └────────────────────────────────────────────────────────────────────────┘
```

- **`engines/base.py`** — the contract. `TtsEngine` Protocol (`name`,
  `native_sample_rate`, `loaded`, `voices()`, `synth_stream()`), the `Persona`
  dataclass (the unit of the catalogue), and pure audio helpers (`to_pcm16`,
  `resample_f32`). No I/O, no framework — trivially testable.
- **`engines/*_engine.py`** — one file per engine. Each wraps an upstream model
  and satisfies `TtsEngine`. They know nothing about HTTP or the registry.
  `EchoEngine` is a deterministic, GPU-free engine used to test everything above
  it without models.
- **`registry.py`** — `EngineRegistry`. Aggregates engines into the `/voices`
  and `/languages` catalogue and resolves `(language, gender) → (engine, voice)`.
  Pure logic over the `TtsEngine` Protocol — no HTTP, no torch.
- **`app.py`** — the transport. FastAPI endpoints that validate input, ask the
  registry to resolve a selection, stream PCM, and map errors to status codes.
  Holds the registry in a module-level `REGISTRY` injected at startup (real
  engines) or by tests (echo) — this seam is what makes the API GPU-free to test.

### Why these boundaries

- You can change an engine's internals without touching the registry or the API.
- You can test the catalogue/resolver (`registry.py`) and the endpoints
  (`app.py`) with zero GPU/models, because everything depends only on the
  `TtsEngine` Protocol, which `EchoEngine` satisfies.
- Adding an engine = add one file implementing `TtsEngine` + register it in
  `app._startup()`. Nothing else changes.

## Request flow (`POST /v1/synthesize/stream`)

1. Validate body (`SynthRequest`: `text` 1..2000, optional `engine`+`voice` or
   `language`+`gender`, optional `sampleRate` default 48000).
2. Resolve the selection via the registry:
   - explicit `engine`+`voice` wins, else
   - resolve `(language, gender)` → default persona (falls back to the language's
     default gender).
3. Check the chosen engine is `loaded` (else `503`).
4. Stream: for each float32 chunk from `engine.synth_stream()`, resample to
   `sampleRate` if needed, convert to int16 PCM, and yield it — so the client
   receives audio before the whole sentence is done.
5. Headers echo the resolved `X-Engine` / `X-Voice` (plus `X-Sample-Rate`,
   `X-Channels`).

## Audio contract

- Wire format: raw little-endian **int16 mono PCM** (`audio/pcm`), no header.
- Sample rate: **48 000 Hz** by default (server resamples from each engine's
  native rate). Callers may request another rate via `sampleRate`.
- Streaming unit: **one sentence per request** (the caller chunks text into
  sentences and pipelines them); within a sentence the server streams chunks as
  the model emits them.

## Error model

| Status | Meaning |
|-------:|---------|
| 400 | unknown engine/voice, unsupported language, no selection, bad text |
| 503 | chosen engine not loaded yet (caller should retry / fall back) |
| 500 | engine raised during synthesis |

All are returned over HTTP so a consumer degrades gracefully (timeout + fallback)
instead of crashing.

## Versioning & releases

`version.json` pins `major.minor` (`0.1`). The build number is monotonic
(`github.run_number`), so the published version is `0.1.<build>` and bumps every
build. `release.yml` builds and pushes `ghcr.io/<owner>/uni-voices` tagged
`0.1.<build>`, `0.1`, and `latest`. See `docs/api.md` for the HTTP reference.
