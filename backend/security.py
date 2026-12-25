"""Security controls shared by the FastAPI app.

The defaults are aimed at a same-origin deployment (nginx/Vite proxy):
documents are off, CORS is limited to local development origins, mutating
requests are rate limited, and the admin-style read endpoints can require an
API key. Every control can be tuned from the environment; see Docs/SECURITY.md.
"""

from __future__ import annotations

import hmac
import os
import re
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from limits import MAX_AUDIO_BYTES, MAX_JSON_BYTES

# Same-origin deployments need no CORS at all. These defaults only cover the
# documented local development servers; a public deployment should set
# ALLOWED_ORIGINS explicitly.
DEFAULT_ORIGINS = (
    "http://localhost",
    "http://127.0.0.1",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
)
_LOCAL_ORIGIN_RE = re.compile(r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$")
_DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")
_AUDIO_PATHS = ("/api/transcribe", "/api/pipeline")
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def docs_enabled() -> bool:
    return os.environ.get("ENABLE_API_DOCS", "0").strip().lower() in {"1", "true", "yes"}


def allow_exact_match_default() -> bool:
    """Kept as a named policy knob; exact lookup is a product feature.

    Evaluation clients must still send false. The default is documented so a
    deployment can change it without hunting through the request schema.
    """
    return os.environ.get("ALLOW_EXACT_MATCH", "1").strip().lower() in {"1", "true", "yes"}


def configured_origins() -> list[str]:
    raw = os.environ.get("ALLOWED_ORIGINS")
    if raw is None:
        return list(DEFAULT_ORIGINS)
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


def _default_cors_mode() -> bool:
    return os.environ.get("ALLOWED_ORIGINS") is None


def cors_settings() -> dict:
    """Keyword arguments for CORSMiddleware.

    With no ALLOWED_ORIGINS set, any localhost/127.0.0.1 port is accepted so
    Vite can move ports during development. Once ALLOWED_ORIGINS is set, only
    the listed origins are accepted. Explicit "*" is still honoured for
    operators who need it, but it is never the default.
    """
    if "*" in configured_origins():
        return {"allow_origins": ["*"], "allow_origin_regex": None}
    if _default_cors_mode():
        return {"allow_origins": [], "allow_origin_regex": _LOCAL_ORIGIN_RE.pattern}
    return {"allow_origins": configured_origins(), "allow_origin_regex": None}


def origin_allowed(origin: str | None) -> bool:
    """Validate a browser Origin.

    A missing Origin is allowed: Unity and other native clients do not send
    one, and browsers always do. A present Origin must match the configured
    list (or the localhost development pattern).
    """
    if not origin:
        return True
    normalized = origin.strip().rstrip("/")
    if "*" in configured_origins():
        return True
    if normalized in configured_origins():
        return True
    return bool(_default_cors_mode() and _LOCAL_ORIGIN_RE.match(normalized))


def admin_api_key() -> str:
    return os.environ.get("API_KEY", "").strip()


async def require_admin_key(request: Request) -> None:
    """Dependency for read endpoints that expose stored user text.

    When API_KEY is unset the endpoints stay open for the local demo (and
    startup logs a warning). Setting API_KEY requires X-API-Key on those
    routes; the public translation and rating paths are unaffected.
    """
    expected = admin_api_key()
    if not expected:
        return
    provided = request.headers.get("x-api-key", "")
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )


def client_key(request: Request) -> str:
    """Rate-limit key: the real client IP behind the bundled nginx.

    X-Forwarded-For is only trusted because the backend port is bound to
    loopback by default. Set TRUST_PROXY_HEADERS=0 when exposing uvicorn
    directly and clients must be keyed by the socket address.
    """
    if os.environ.get("TRUST_PROXY_HEADERS", "1") == "1":
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",", 1)[0].strip()[:64] or "unknown"
    return request.client.host if request.client else "unknown"


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Baseline response headers for API, clip and error responses."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        headers = response.headers
        headers.setdefault("X-Content-Type-Options", "nosniff")
        headers.setdefault("X-Frame-Options", "DENY")
        headers.setdefault("Referrer-Policy", "no-referrer")
        headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        headers.setdefault("X-Permitted-Cross-Domain-Policies", "none")
        headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")

        path = request.url.path
        if path.startswith("/api/") and not path.startswith(_DOCS_PATHS):
            headers.setdefault(
                "Content-Security-Policy",
                "default-src 'none'; frame-ancestors 'none'; base-uri 'none'",
            )

        forwarded_proto = request.headers.get("x-forwarded-proto", "")
        forwarded_proto = forwarded_proto.split(",", 1)[0].strip().lower()
        if request.url.scheme == "https" or forwarded_proto == "https":
            headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000"
            )
        return response


class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
    """Reject oversized declared bodies before FastAPI parses them.

    Multipart uploads are limited to the audio cap plus multipart overhead;
    JSON endpoints get a small cap that comfortably fits the schema limits.
    Chunked bodies without Content-Length are still bounded by the endpoint
    read cap and the WebSocket guards.
    """

    async def dispatch(self, request: Request, call_next):
        if request.method in _MUTATING_METHODS and request.url.path.startswith("/api/"):
            raw_length = request.headers.get("content-length")
            if raw_length:
                try:
                    declared = int(raw_length)
                except ValueError:
                    declared = 0
                if request.url.path in _AUDIO_PATHS:
                    max_bytes = MAX_AUDIO_BYTES + 1024 * 1024
                else:
                    max_bytes = MAX_JSON_BYTES
                if declared > max_bytes:
                    return JSONResponse(
                        {"detail": "Request body too large"},
                        status_code=413,
                        headers={"Connection": "close"},
                    )
        return await call_next(request)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Per-client sliding-window limit for mutating API requests.

    RATE_LIMIT_PER_MINUTE=0 disables it. The window is in-process, which is
    sufficient for the single backend container this project runs.
    """

    def __init__(self, app, limit_per_minute: int | None = None):
        super().__init__(app)
        if limit_per_minute is None:
            try:
                limit_per_minute = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "120"))
            except ValueError:
                limit_per_minute = 120
        self.limit = max(0, limit_per_minute)
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def _retry_after(self, key: str, now: float) -> int:
        window_start = now - 60.0
        hits = self._hits[key]
        while hits and hits[0] <= window_start:
            hits.popleft()
        if len(hits) >= self.limit:
            return max(1, int(hits[0] + 60.0 - now) + 1)
        hits.append(now)
        return 0

    async def dispatch(self, request: Request, call_next):
        if (
            self.limit <= 0
            or request.method not in _MUTATING_METHODS
            or not request.url.path.startswith("/api/")
        ):
            return await call_next(request)

        key = client_key(request)
        now = time.monotonic()
        with self._lock:
            # X-Forwarded-For is client-controlled. Bound the table so a
            # spoofing client cannot grow it without limit.
            if len(self._hits) > 10_000:
                self._hits.clear()
            retry_after = self._retry_after(key, now)
            if not self._hits[key]:
                self._hits.pop(key, None)
        if retry_after:
            return JSONResponse(
                {"detail": "Too many requests"},
                status_code=429,
                headers={"Retry-After": str(retry_after)},
            )
        return await call_next(request)


def startup_warnings() -> list[str]:
    warnings = []
    if not docs_enabled():
        warnings.append(
            "API docs are disabled (set ENABLE_API_DOCS=1 to expose /docs)."
        )
    if "*" in configured_origins():
        warnings.append("ALLOWED_ORIGINS is '*': any website can call the API.")
    if not admin_api_key():
        warnings.append(
            "API_KEY is unset: /api/history, /api/sessions and "
            "/api/evaluation/runs are readable without authentication."
        )
    return warnings
