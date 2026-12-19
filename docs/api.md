# uni-voices — HTTP API reference

Base URL (as deployed by Cortex): `http://127.0.0.1:8000` (loopback only).
All responses are JSON except the audio stream, which is `audio/pcm`.

## `GET /health`

Service liveness + per-engine readiness. `200` while any engine can serve;
`503` when ANY engine is fatal (`state: "fatal"`), even if others can still serve, so the
container restarts and recovers it. Per-engine
`loaded` drives a consumer's per-engine readiness/fallback. `state` is one of
`available`, `idle` (evicted, reloads on demand), `inference`, `fatal`
(CUDA/cuDNN/cuBLAS fault; needs a process restart, requests get 503) or
`unavailable`. Transient out-of-memory is not fatal. `lastError` carries the
latest failure. A failure after the response has started aborts the connection.

```json
{
  "ready": true,
  "engines": {
    "kokoro":   {"loaded": true,  "device": "cuda", "nativeSampleRate": 24000},
    "roest-da": {"loaded": true,  "device": "cuda", "nativeSampleRate": 24000},
    "silero-v5-russian": {"loaded": false, "device": "cuda", "nativeSampleRate": 48000}
  }
}
```

## `GET /voices`

Persona catalogue. Optional filters: `?engine=`, `?language=`, `?gender=`.

```json
[
  {"id":"af_heart","engine":"kokoro","language":"en","gender":"female","default":true,"description":"American — Heart"}
]
```

A **persona** is a concrete, gender-tagged voice for a language. `default:true`
marks the voice chosen when a caller asks for a `(language, gender)` without a
specific `voice`.

## `GET /languages`

Supported languages with the genders available and the default gender.

```json
[
  {"language":"en","engines":["kokoro"],"genders":["male","female"],"defaultGender":"female"}
]
```

## `POST /v1/synthesize/stream`

The generate endpoint. Streams `audio/pcm` (LE int16 mono) as it is produced.

**Body — two selection modes:**

Explicit engine + voice:
```json
{"engine":"kokoro","voice":"af_heart","text":"<one sentence>","sampleRate":48000}
```

Resolved by language + persona/gender:
```json
{"language":"en","gender":"female","text":"<one sentence>"}
```

| Field | Required | Notes |
|-------|----------|-------|
| `text` | yes | 1..2000 chars |
| `engine` + `voice` | mode a | explicit; wins if present |
| `language` | mode b | ISO 639-1 |
| `gender` | no | `male`/`female`; defaults to the language's `defaultGender` |
| `sampleRate` | no | default `48000`; server resamples |

**Response:** `200`, `Content-Type: audio/pcm`, headers `X-Sample-Rate`,
`X-Channels: 1`, and the resolved `X-Engine` / `X-Voice`. Body = streamed
little-endian int16 mono PCM.

**`204`** (no body): validated input the engine cannot pronounce — no letters/digits
(punctuation only), text outside the engine's script (e.g. Latin for Silero Russian) or
Silero rejecting the text, or any engine finishing without audio and without an error (e.g. Kokoro g2p yielding no segments). A deliberate no-audio outcome, not a fault. A `200` with an
empty/short body is NOT this: it means a failed synthesis.

**Errors:** `400` (unknown engine/voice, unknown gender, unsupported language, no
selection, empty/oversized text, out-of-range `sampleRate`), `503` (engine not
loaded), `500` (synthesis failed). Note: the first audio chunk is produced
*before* the `200` is sent, so a synthesis failure that happens immediately
returns `500`; a failure *after* streaming has begun can only truncate the body
(inherent to chunked streaming) — clients should treat a short/empty stream as a
failed synthesis.

### Example (curl)

```bash
curl -N -X POST http://127.0.0.1:8000/v1/synthesize/stream \
  -H 'content-type: application/json' \
  -d '{"language":"en","gender":"female","text":"Hello there."}' \
  --output out.pcm
# play raw: ffplay -f s16le -ar 48000 -ac 1 out.pcm
```
