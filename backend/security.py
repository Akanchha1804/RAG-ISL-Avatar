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


def production_mode() -> bool:
    return os.environ.get("ISL_ENV", "development").lower() == "production"


def allow_legacy_avatar() -> bool:
    # The legacy native-player socket broadcasts every user's signs to every
    # connected avatar. The Unity WebGL iframe uses private postMessage instead.
    return not production_mode() and os.environ.get("ISL_ALLOW_LEGACY_AVATAR", "0") == "1"


def validate_production_config() -> None:
    """Fail before serving when a public deployment is misconfigured."""
    if not production_mode():
        return
    from sqlalchemy.engine import make_url
    errors = []
    if len(admin_api_key()) < 32:
        errors.append("API_KEY must be a random secret of at least 32 characters")
    raw_db = os.environ.get("DATABASE_URL", "")
    try:
        password = make_url(raw_db).password or ""
    except Exception:
        password = ""
    if len(password) < 24 or password in {"isl_password", "replace-with-a-long-random-secret"}:
        errors.append("DATABASE_URL must contain a non-default database password")
    origins = configured_origins()
    # The local Docker launcher publishes only to loopback. Retain every
    # production security/readiness check while explicitly allowing its two
    # local browser addresses. Public deployments never set this flag.
    local_release = os.environ.get("ISL_LOCAL_LOOPBACK_RELEASE", "0") == "1"
    if local_release:
        if _default_cors_mode() or not origins or any(
            not re.fullmatch(r"http://(?:127\.0\.0\.1|localhost):8082", origin)
            for origin in origins
        ):
            errors.append("Local release requires explicit loopback HTTP origins on port 8082")
    elif _default_cors_mode() or not origins or any(
        not re.fullmatch(r"https://[^/\s*]+", origin) for origin in origins
    ):
        errors.append("ALLOWED_ORIGINS must list explicit HTTPS frontend origins")
    if docs_enabled():
        errors.append("ENABLE_API_DOCS must be disabled in production")
    try:
        limit = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "120"))
    except ValueError:
        limit = 0
    if limit <= 0:
        errors.append("RATE_LIMIT_PER_MINUTE must be a positive integer in production")
    if os.environ.get("ISL_WARMUP_MODELS", "1") != "1":
        errors.append("production requires model warmup")
    if os.environ.get("ISL_REQUIRE_MODELS", "1") != "1":
        errors.append("production requires the fine-tuned gloss model")
    if errors:
        raise RuntimeError("Invalid production configuration: " + "; ".join(errors))


def admin_api_key() -> str:
    return os.environ.get("API_KEY", "").strip()


async def require_admin_key(request: Request) -> None:
    """Dependency for read endpoints that expose stored user text.

    Without a key, sensitive endpoints fail closed. A local fixture/demo can
    explicitly opt into unauthenticated reads; production never allows this.
    """
    expected = admin_api_key()
    if not expected:
        if not production_mode() and os.environ.get("ISL_ALLOW_UNAUTHENTICATED_ADMIN", "0") == "1":
            return
        raise HTTPException(status_code=503, detail="Admin access is not configured")
    provided = request.headers.get("x-api-key", "")
    if not provided or not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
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
    if os.environ.get("TRUST_PROXY_HEADERS", "0") == "1":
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
        if request.url.scheme == "https" or (os.environ.get("TRUST_PROXY_HEADERS", "0") == "1" and forwarded_proto == "https"):
            headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000"
            )
        return response


class RequestSizeLimitMiddleware:
    """Enforce the real body size, including chunked uploads, before parsing."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope["method"] not in _MUTATING_METHODS
                or not scope["path"].startswith("/api/")):
            return await self.app(scope, receive, send)
        cap = MAX_AUDIO_BYTES + 1024 * 1024 if scope["path"] in _AUDIO_PATHS else MAX_JSON_BYTES
        headers = dict(scope.get("headers", []))
        declared = headers.get(b"content-length", b"0")
        try:
            too_large = int(declared) > cap or int(declared) < 0
        except ValueError:
            too_large = True
        if too_large:
            return await JSONResponse({"detail": "Request body too large"}, status_code=413)(
                scope, receive, send)
        chunks = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            size += len(message.get("body", b""))
            if size > cap:
                return await JSONResponse({"detail": "Request body too large"}, status_code=413)(
                    scope, receive, send)
            chunks.append(message)
            if not message.get("more_body", False):
                break
        buffered = iter(chunks)

        async def replay():
            try:
                return next(buffered)
            except StopIteration:
                return await receive()

        return await self.app(scope, replay, send)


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

    def check(self, key: str) -> int:
        if self.limit <= 0:
            return 0
        with self._lock:
            now = time.monotonic()
            if len(self._hits) >= 10000:
                # Expire inactive callers rather than granting a new quota to
                # every caller when the table fills.
                for old_key in list(self._hits):
                    if self._hits[old_key][-1] <= now - 60.0:
                        del self._hits[old_key]
                if key not in self._hits and len(self._hits) >= 10000:
                    return 60
            return self._retry_after(key, now)

    async def dispatch(self, request: Request, call_next):
        if (
            self.limit <= 0
            or (request.method not in _MUTATING_METHODS and request.url.path != "/api/search")
            or not request.url.path.startswith("/api/")
        ):
            return await call_next(request)

        retry_after = self.check(client_key(request))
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
            "/api/evaluation/runs are closed unless development-only access is explicitly enabled."
        )
    return warnings
