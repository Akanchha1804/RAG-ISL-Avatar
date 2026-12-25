"""Request-size and input limits, shared by schemas, REST and WebSocket paths.

Everything is overridable from the environment so a deployment can tighten a
limit without a code change. The defaults match the web client: a 2,000
character text prompt, a 10 MB audio recording (about 13.4 MB as base64, below
uvicorn's 16 MB WebSocket frame cap) and at most 200 gloss tokens.
"""

from __future__ import annotations

import os


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value >= minimum else default


MAX_TEXT_CHARS = _int_env("MAX_TEXT_CHARS", 2000)
MAX_AUDIO_BYTES = _int_env("MAX_AUDIO_MB", 10) * 1024 * 1024
MAX_AUDIO_B64_CHARS = ((MAX_AUDIO_BYTES + 2) // 3) * 4 + 16
MAX_GLOSS_TOKENS = _int_env("MAX_GLOSS_TOKENS", 200)
MAX_GLOSS_CHARS = _int_env("MAX_GLOSS_CHARS", 100)
MAX_SESSION_ID_CHARS = 64
MAX_JSON_BYTES = _int_env("MAX_JSON_KB", 64) * 1024
MAX_WS_CONNECTIONS = _int_env("MAX_WS_CONNECTIONS", 32)
