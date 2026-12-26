import asyncio
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

import security


def test_unconfigured_admin_is_closed(client, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("ISL_ALLOW_UNAUTHENTICATED_ADMIN", raising=False)
    for path in ("/api/history", "/api/sessions", "/api/evaluation/runs", "/api/ratings/summary"):
        assert client.get(path).status_code == 503


def test_production_cannot_opt_into_unsafe_demo_settings(client, monkeypatch):
    monkeypatch.setenv("ISL_ENV", "production")
    monkeypatch.setenv("ISL_ALLOW_UNAUTHENTICATED_ADMIN", "1")
    monkeypatch.setenv("ISL_ALLOW_LEGACY_AVATAR", "1")
    monkeypatch.delenv("API_KEY", raising=False)
    assert client.get("/api/history").status_code == 503
    with pytest.raises(Exception):
        with client.websocket_connect("/api/avatar/ws"):
            pass


def test_production_configuration_rejects_default_credentials_and_wildcard(monkeypatch):
    monkeypatch.setenv("ISL_ENV", "production")
    monkeypatch.setenv("API_KEY", "short")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://isl_user:isl_password@db/isl")
    monkeypatch.setenv("ALLOWED_ORIGINS", "*")
    with pytest.raises(RuntimeError, match="Invalid production configuration"):
        security.validate_production_config()


def test_production_config_accepts_strong_explicit_values(monkeypatch):
    monkeypatch.setenv("ISL_ENV", "production")
    monkeypatch.setenv("API_KEY", "a" * 48)
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://isl_user:" + "b" * 48 + "@db/isl")
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://isl.example")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "60")
    monkeypatch.setenv("ISL_WARMUP_MODELS", "1")
    monkeypatch.setenv("ISL_REQUIRE_MODELS", "1")
    monkeypatch.setenv("ENABLE_API_DOCS", "0")
    security.validate_production_config()


def test_untrusted_forwarded_header_cannot_spoof_rate_limit(monkeypatch):
    monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)
    request = SimpleNamespace(client=SimpleNamespace(host="192.0.2.3"),
                              headers={"x-forwarded-for": "192.0.2.4"})
    assert security.client_key(request) == "192.0.2.3"


def test_chunked_body_limit(monkeypatch):
    monkeypatch.setattr(security, "MAX_JSON_BYTES", 32)
    app = FastAPI()
    app.add_middleware(security.RequestSizeLimitMiddleware)

    @app.post("/api/probe")
    async def probe(request: Request):
        return {"size": len(await request.body())}

    with TestClient(app) as client:
        assert client.post("/api/probe", content=iter([b"a" * 10, b"b" * 10])).json() == {"size": 20}
        assert client.post("/api/probe", content=iter([b"a" * 20, b"b" * 20])).status_code == 413


def test_production_does_not_persist_translations(monkeypatch):
    import crud
    import database
    monkeypatch.setenv("ISL_ENV", "production")
    monkeypatch.setenv("ISL_STORE_TRANSLATIONS", "1")

    attempts = []
    def forbidden():
        attempts.append(True)
        raise AssertionError("translation retention must be disabled in production")

    monkeypatch.setattr(database, "AsyncSessionLocal", forbidden)
    asyncio.run(crud.log_translation_background(input_text="private test"))
    assert not attempts

def test_audio_duration_limit_without_loading_whisper(monkeypatch):
    import io
    import wave
    import stt
    monkeypatch.setenv("ISL_ENV", "production")
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16000 * 61)
    with pytest.raises(ValueError, match="60 seconds"):
        stt.transcribe_bytes(audio.getvalue(), "long.wav")


def test_production_short_audio_validation():
    import io
    import wave
    from stt import validate_audio_duration
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16000)
    validate_audio_duration(audio.getvalue())

@pytest.mark.parametrize("origins,local_release,allowed", [
    ("https://isl.example", "0", True),
    ("http://127.0.0.1:8082", "0", False),
    ("http://127.0.0.1:8082,http://localhost:8082", "1", True),
    ("http://example.net:8082", "1", False),
    ("http://localhost:9000", "1", False),
    ("*", "1", False),
    ("http://localhost:8082,https://evil.example", "1", False),
])
def test_production_local_release_origin_policy(monkeypatch, origins, local_release, allowed):
    monkeypatch.setenv("ISL_ENV", "production")
    monkeypatch.setenv("API_KEY", "a" * 48)
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://isl_user:" + "b" * 48 + "@db/isl")
    monkeypatch.setenv("ALLOWED_ORIGINS", origins)
    monkeypatch.setenv("ISL_LOCAL_LOOPBACK_RELEASE", local_release)
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "60")
    monkeypatch.setenv("ISL_WARMUP_MODELS", "1")
    monkeypatch.setenv("ISL_REQUIRE_MODELS", "1")
    monkeypatch.setenv("ENABLE_API_DOCS", "0")
    if allowed:
        security.validate_production_config()
    else:
        with pytest.raises(RuntimeError, match="Invalid production configuration"):
            security.validate_production_config()
