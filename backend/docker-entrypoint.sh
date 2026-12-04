#!/bin/sh
# Production entrypoint: apply database migrations before serving traffic.
#
# The app still calls Base.metadata.create_all() during lifespan as a dev
# fallback, but that cannot evolve an existing schema. Alembic is the source of
# truth; if DATABASE_URL is set, the container must not start on an old schema.
set -eu

if [ -n "${DATABASE_URL:-}" ]; then
    echo "[entrypoint] applying database migrations"
    attempt=1
    until alembic upgrade head; do
        if [ "$attempt" -ge 30 ]; then
            echo "[entrypoint] migrations failed after $attempt attempts" >&2
            exit 1
        fi
        echo "[entrypoint] database not ready (attempt $attempt/30), retrying in 2s" >&2
        attempt=$((attempt + 1))
        sleep 2
    done
    echo "[entrypoint] database is at the latest migration"

    if [ "${ISL_SEED_CLIPS:-0}" = "1" ]; then
        echo "[entrypoint] seeding clip inventory"
        python seed_clip_db.py || echo "[entrypoint] clip seed failed (non-fatal)"
    fi
fi

exec "$@"
