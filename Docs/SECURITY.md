# Security controls

This backend is an assistive prototype, not an authentication provider. The
controls below reduce accidental exposure and abuse; they do not turn it into a
multi-tenant service. Public translation and rating routes remain available to
the frontend without accounts.

## Applied controls

| Area | Control |
|---|---|
| Interactive docs | `/docs`, `/redoc` and `/openapi.json` are disabled unless `ENABLE_API_DOCS=1`. |
| CORS | Default is localhost development origins only (any port). Set `ALLOWED_ORIGINS` to an explicit comma-separated list for a public deployment. `*` is honoured but warned about at startup. |
| Admin reads | `/api/history`, `/api/sessions`, `/api/ratings/summary` and `/api/evaluation/runs` require `X-API-Key` when `API_KEY` is set. |
| Body size | JSON API bodies are capped at 64 KB (`MAX_JSON_KB`); audio uploads at `MAX_AUDIO_MB` (10 MB default), enforced by both `Content-Length` and the endpoint read cap. |
| Text/token size | `MAX_TEXT_CHARS` (2,000) for REST and WebSocket text; 200 gloss tokens / 100 characters per token. |
| Rate limiting | `RATE_LIMIT_PER_MINUTE` (120 default) per client IP on mutating `/api/` requests. In-process, single container. |
| WebSocket | Browser `Origin` is checked against the same allowed origins; native clients without an `Origin` are accepted. Connection cap `MAX_WS_CONNECTIONS`. Oversized text/audio/base64 is rejected before decoding. |
| Response headers | `nosniff`, `X-Frame-Options: DENY`, `no-referrer`, restrictive `Permissions-Policy`, CSP on API JSON, and HSTS when the request arrives over HTTPS (`X-Forwarded-Proto`). Uvicorn's `Server` header is disabled. |
| Diagnostics | `/api/health` no longer returns absolute filesystem paths or raw exception text; `/api/coverage` returns a directory basename. |
| Database exposure | Postgres is published on `127.0.0.1` only. The backend is loopback-bound by default; nginx proxies it. |
| Error messages | Database failures return the exception type, not connection strings. WebSocket pipeline errors preserve validation messages and reduce unexpected failures to their type. |

## Environment variables

See [`.env.example`](../.env.example) for the full list. The security-relevant
ones are `ALLOWED_ORIGINS`, `ENABLE_API_DOCS`, `API_KEY`,
`RATE_LIMIT_PER_MINUTE`, `MAX_TEXT_CHARS`, `MAX_AUDIO_MB`, `MAX_JSON_KB`,
`MAX_WS_CONNECTIONS`, `ALLOW_EXACT_MATCH`, `BACKEND_BIND` and
`TRUST_PROXY_HEADERS`.

`TRUST_PROXY_HEADERS=1` (default) takes the client IP from the first
`X-Forwarded-For` value, which is correct behind the bundled nginx and the
loopback-bound backend port. Set it to `0` if uvicorn is exposed directly and
clients must be keyed by socket address.

## Deployment checklist

1. Terminate TLS at nginx or an upstream proxy. The compose stack itself is
   HTTP; HSTS is emitted only when the backend sees `X-Forwarded-Proto: https`.
2. Set a strong `POSTGRES_PASSWORD` before the first `docker compose up`.
   An existing volume keeps its original password. Rotate it with:
   `docker compose -p islprod exec postgres psql -U isl_user -d isl_avatar -c "ALTER USER isl_user WITH PASSWORD '<new>';"`
   then update `.env` and recreate the backend.
3. Set `API_KEY` to a long random value if the history/session/evaluation
   routes should not be world-readable. The frontend does not call them.
4. Set `ALLOWED_ORIGINS` to the real frontend origin(s); keep `ENABLE_API_DOCS=0`.
5. Keep `BACKEND_BIND=127.0.0.1` and `POSTGRES_PORT` loopback-bound unless LAN
   access is intentional; the frontend on `FRONTEND_PORT` remains reachable.
6. Rate limiting is per process. A multi-worker or multi-replica deployment
   needs a shared limiter (proxy/WAF or Redis).
7. `/api/ratings` is intentionally public so reviewers can submit feedback.
   It is body-capped and rate-limited but not authenticated; do not treat the
   ratings table as trusted without review.

## Verification

```powershell
# Docs off, headers present, foreign Origin rejected
curl.exe -i http://127.0.0.1:8001/docs
curl.exe -i http://127.0.0.1:8001/api/coverage
curl.exe -i -H "Origin: https://evil.example" http://127.0.0.1:8001/api/coverage

# Admin route behaviour with a key configured
curl.exe -i http://127.0.0.1:8001/api/history
curl.exe -i -H "X-API-Key: $env:API_KEY" http://127.0.0.1:8001/api/history
```

Automated coverage lives in `backend/tests/test_security.py`.
