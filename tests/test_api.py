def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ready"] is True
    assert body["engines"]["echo"]["loaded"] is True
    assert body["engines"]["echo"]["nativeSampleRate"] == 24000


def test_voices(client):
    r = client.get("/voices")
    ids = {v["id"] for v in r.json()}
    assert ids == {"e_fem", "e_male"}
    assert {v["id"] for v in client.get("/voices?gender=male").json()} == {"e_male"}


def test_languages(client):
    r = client.get("/languages")
    en = next(l for l in r.json() if l["language"] == "en")
    assert set(en["genders"]) == {"male", "female"}


def test_stream_explicit(client):
    r = client.post("/v1/synthesize/stream",
                    json={"engine": "echo", "voice": "e_fem", "text": "abc"})
    assert r.status_code == 200
    assert r.headers["x-sample-rate"] == "48000"
    assert r.headers["x-channels"] == "1"
    assert r.headers["x-engine"] == "echo"
    assert r.headers["x-voice"] == "e_fem"
    # echo: 2 chunks * 3 samples @24k -> resampled to 48k (*2) -> 12 samples -> 24 bytes
    assert len(r.content) == 24


def test_stream_resolved_language_gender(client):
    r = client.post("/v1/synthesize/stream",
                    json={"language": "en", "gender": "male", "text": "ab"})
    assert r.status_code == 200
    assert r.headers["x-voice"] == "e_male"


def test_stream_unknown_engine_400(client):
    r = client.post("/v1/synthesize/stream",
                    json={"engine": "nope", "voice": "x", "text": "a"})
    assert r.status_code == 400


def test_stream_unknown_voice_400(client):
    r = client.post("/v1/synthesize/stream",
                    json={"engine": "echo", "voice": "nope", "text": "a"})
    assert r.status_code == 400


def test_stream_unsupported_language_400(client):
    r = client.post("/v1/synthesize/stream", json={"language": "zz", "text": "a"})
    assert r.status_code == 400


def test_stream_no_selection_400(client):
    r = client.post("/v1/synthesize/stream", json={"text": "a"})
    assert r.status_code == 400


def test_stream_unknown_gender_400(client):
    r = client.post("/v1/synthesize/stream", json={"language": "en", "gender": "robot", "text": "a"})
    assert r.status_code == 400


def test_stream_engine_failure_returns_500(client_failing):
    # The engine raises on first chunk; priming surfaces it as 500 (not a
    # truncated 200) — see app.py synthesize_stream.
    r = client_failing.post("/v1/synthesize/stream",
                            json={"engine": "echo", "voice": "e_fem", "text": "a"})
    assert r.status_code == 500


def test_stream_sample_rate_out_of_range_422(client):
    r = client.post("/v1/synthesize/stream",
                    json={"engine": "echo", "voice": "e_fem", "text": "a", "sampleRate": 999999})
    assert r.status_code == 422


def test_stream_empty_text_rejected(client):
    r = client.post("/v1/synthesize/stream",
                    json={"engine": "echo", "voice": "e_fem", "text": ""})
    assert r.status_code in (400, 422)


def test_stream_empty_output_without_error_is_an_explicit_204(client_empty):
    # An engine that completes without audio or error produced nothing to say: 204, never
    # a 500 and never an ambiguous empty 200 (which clients treat as a failed stream).
    r = client_empty.post("/v1/synthesize/stream",
                          json={"engine": "echo", "voice": "e_fem", "text": "abc"})
    assert r.status_code == 204
    assert len(r.content) == 0
