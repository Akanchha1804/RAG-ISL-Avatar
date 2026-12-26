"""Start the ISL backend on the first free port.

`uvicorn main:app --port 8000` dies with WinError 10048 when another service
already owns the port. On this machine a Docker container publishes 8000, so
the documented port is often busy. This launcher binds the first free port and
prints it; the Vite proxy follows via ISL_BACKEND_URL.

Usage (same interpreter/PYTHONPATH as `uvicorn main:app`):

    python serve.py                  # 8000, else 8010, 8020, ...
    python serve.py --port 8010      # start at 8010
    python serve.py --strict-port    # fail if the requested port is busy
    ISL_PORT=8010 python serve.py    # same as --port
"""

import argparse
import asyncio
import os
import socket
import sys


def port_is_free(port: int, host: str = "0.0.0.0") -> bool:
    """True when a plain bind succeeds (no SO_REUSEADDR, which lies on Windows)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def pick_port(start: int, host: str, attempts: int = 50) -> int:
    for port in range(start, start + attempts):
        if port_is_free(port, host):
            return port
    raise SystemExit(
        f"[serve] No free port in {start}-{start + attempts - 1} on {host}."
    )


def selector_loop_factory():
    # Windows Proactor sockets can lose their accept loop after Docker/WSL
    # restarts (WinError 64). The local HTTP/WS API needs no subprocess I/O.
    return asyncio.SelectorEventLoop()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the ISL backend on a free port.")
    parser.add_argument(
        "--host", default=os.environ.get("ISL_HOST", "127.0.0.1"),
        help="Bind address (default loopback; use the frontend proxy for LAN access).",
    )
    parser.add_argument(
        "--port", type=int, default=None,
        help="First port to try (default ISL_PORT or 8000).",
    )
    parser.add_argument(
        "--strict-port", action="store_true",
        help="Exit instead of moving to the next port when the first is busy.",
    )
    args = parser.parse_args()

    start = args.port or int(os.environ.get("ISL_PORT", "8000"))

    if not port_is_free(start, args.host):
        if args.strict_port:
            print(f"[serve] Port {start} is already in use on {args.host}.", file=sys.stderr)
            return 1
        port = pick_port(start, args.host)
        print(f"[serve] Port {start} is busy - using {port} instead.")
    else:
        port = start

    print(f"[serve] ISL backend: http://127.0.0.1:{port}")
    print(f"[serve] Frontend proxy: set ISL_BACKEND_URL=http://127.0.0.1:{port}")
    print(f"[serve] API docs: http://127.0.0.1:{port}/docs")

    # Allow `python backend/serve.py` from the repo root as well as from
    # backend/: uvicorn resolves "main:app" through sys.path.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    import uvicorn

    uvicorn.run("main:app", host=args.host, port=port,
                loop="serve:selector_loop_factory" if sys.platform == "win32" else "auto",
                server_header=False, ws_max_size=16777216)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
