"""Security controls: docs, CORS, headers, body caps, admin key, rate limit."""

import pytest

import security


def test_api_docs_are_off_by_default(client):
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_security_headers_are_set_on_api_responses(client):
    resp = client.get("/api/coverage")
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["referrer-policy"] == "no-referrer"
    assert "default-src 'none'" in resp.headers["content-security-policy"]


def test_default_cors_allows_local_and_rejects_foreign_origin(client):
    allowed = client.get(
        "/api/coverage", headers={"Origin": "http://localhost:5173"}
    )
    assert allowed.headers.get("access-control-allow-origin") == (
        "http://localhost:5173"
    )

    rejected = client.get(
        "/api/coverage", headers={"Origin": "https://evil.example"}
    )
    assert "access-control-allow-origin" not in rejected.headers


def test_explicit_origins_disable_the_localhost_pattern(monkeypatch):
    monkeypatch.setenv(
        "ALLOWED_ORIGINS", "https://app.example, https://second.example/"
    )
    settings = security.cors_settings()
    assert settings["allow_origins"] == [
        "https://app.example",
        "https://second.example",
    ]
    assert settings["allow_origin_regex"] is None
    assert security.origin_allowed("https://app.example") is True
    assert security.origin_allowed("http://localhost:5173") is False


def test_missing_origin_is_allowed_for_native_clients(monkeypatch):
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    assert security.origin_allowed(None) is True
    assert security.origin_allowed("http://127.0.0.1:9000") is True
    assert security.origin_allowed("https://evil.example") is False


def test_translate_rejects_oversized_text(client):
    resp = client.post("/api/translate", json={"text": "x" * 2001})
    assert resp.status_code == 422


def test_animate_rejects_too_many_tokens(client):
    resp = client.post(
        "/api/animate", json={"gloss_sequence": ["HI"] * 201}
    )
    assert resp.status_code == 422


def test_oversized_upload_is_rejected_before_transcription(client):
    payload = b"0" * (11 * 1024 * 1024)
    resp = client.post(
        "/api/transcribe",
        files={"file": ("too-big.wav", payload, "audio/wav")},
    )
    assert resp.status_code == 413


def test_admin_read_endpoints_require_api_key_when_configured(monkeypatch, client):
    monkeypatch.setenv("API_KEY", "test-secret")
    assert client.get("/api/history").status_code == 401
    assert client.get("/api/sessions").status_code == 401
    assert client.get("/api/ratings/summary").status_code == 401
    assert client.get("/api/evaluation/runs").status_code == 401

    allowed = client.get(
        "/api/history", headers={"X-API-Key": "test-secret"}
    )
    assert allowed.status_code == 200


def test_websocket_rejects_foreign_origin(client):
    # Starlette reports a pre-accept close as a denial/disconnect exception.
    with pytest.raises(Exception):
        with client.websocket_connect(
            "/api/pipeline/ws", headers={"origin": "https://evil.example"}
        ) as ws:
            ws.receive_json()


def test_rate_limit_middleware_enforces_the_window():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    limited = FastAPI()

    @limited.post("/api/probe")
    def probe():
        return {"ok": True}

    limited.add_middleware(security.RateLimitMiddleware, limit_per_minute=2)

    with TestClient(limited) as client:
        assert client.post("/api/probe").status_code == 200
        assert client.post("/api/probe").status_code == 200
        blocked = client.post("/api/probe")
        assert blocked.status_code == 429
        assert int(blocked.headers["retry-after"]) >= 1
