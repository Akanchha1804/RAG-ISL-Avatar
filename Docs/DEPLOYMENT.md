# Production deployment

The supported production target is **Docker Compose on one host**. It ships the
React build (including the Unity WebGL player), the FastAPI backend, PostgreSQL,
and an nginx same-origin proxy. `render.yaml` remains as a secondary blueprint;
see [Render](#render) for its model-weight caveat.

## What the stack does

- `backend` runs as a non-root user. Its entrypoint applies `alembic upgrade
  head` before starting uvicorn, so a deploy never serves an old schema. It then
  seeds the clip inventory from the tracked mapping (idempotent).
- `postgres` stores clips, sessions, translation history, evaluation runs, and
  human ratings. Data lives in the `postgres_data` volume.
- `frontend` is a static nginx image. It proxies `/api` (including the
  WebSocket), `/animations`, `/clips_web`, `/clips`, `/sentence_clips`,
  `/landmarks`, and `/avatar` to the backend. Without those routes the built app
  falls through to the SPA shell and the avatar cannot load.
- `backend/animations` is mounted read-only at `/app/animations`. Bakes are
  generated data, not build output: an image built before the latest bake keeps
  serving its older copy, and the avatar silently skips those signs. The mount
  makes a new bake playable without a rebuild; restart the backend so the seed
  can refresh the Postgres inventory.
- The FAISS index is rebuilt on demand from the tracked mapping and split
  manifest, and cached in the `index_data` volume.
- `/api/health` is diagnostic (always 200). `/api/ready` is strict and returns
  503 when the database, mapping, landmarks, animations, VRM, or required T5
  checkpoint is missing.
- The image bakes the two small text models (MiniLM for retrieval, OPUS-MT for
  Hindi) at build time. The first request no longer waits on a Hugging Face
  download, and a host without outbound access still runs. Flan-T5 and Whisper
  are too large for the image and are mounted from `backend/models/`.

## Prerequisites

- Docker Engine 24+ with Compose v2.
- At least 8 GB RAM for T5 + Whisper + MiniLM on CPU, and ~20 GB free disk.
- The fine-tuned checkpoint at `backend/models/isl_gloss_t5/` containing at
  least `config.json`, tokenizer files, and the model weights.
- The media directory `ISL_MediaPipe/` from the project: compose mounts its
  `output_landmarks/`, `sentence_mapping.json`, and `gloss_landmarks.json`
  read-only. These are the landmark data and corpus mapping, not derived files.
- The baked avatar clips at `backend/animations/` (4,779 gloss clips, the
  sentence clips, and 26 fingerspelling letters). Compose mounts the directory;
  without it the avatar has gloss text but no motion.
- Optional: `backend/models/faster-whisper-large-v3-turbo/` for offline voice.
  Without it, faster-whisper downloads the model into the Hugging Face cache on
  first use.
- Optional: `Dataset/` for the optional 2D source-signer reference clips (served at
  `/clips` and `/clips_web`). The Unity renderer uses the baked landmark JSON
  and does not need it.

Check the checkpoint before starting:

```bash
ls backend/models/isl_gloss_t5/config.json
du -sh backend/models/isl_gloss_t5
```

The Unity player is committed under `frontend/public/unity/`, so no Unity
licence is needed to deploy. Rebuild it only when the avatar code changes; see
`Docs/UNITY_WEBGL.md`.

## Configure

```bash
cp .env.example .env
# edit .env: set a real POSTGRES_PASSWORD and the ports you want to expose
```

| Variable | Default | Purpose |
|---|---|---|
| `POSTGRES_PASSWORD` | `isl_password` | Database password; change it |
| `POSTGRES_PORT` | `5433` | Host port for Postgres |
| `BACKEND_PORT` | `8000` | Host port for the API |
| `FRONTEND_PORT` | `5173` | Host port for the web app |
| `ISL_REQUIRE_MODELS` | `1` | `0` allows a deliberately degraded word-by-word deployment |
| `ISL_SEED_CLIPS` | `1` | Seed/refresh the clip inventory from the tracked mapping on boot |
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins; set the public frontend origin when it is not same-origin |

Do not publish the Postgres port on a public interface. If the host already
runs Postgres, set `POSTGRES_PORT` to a free port; the backend reaches the
container over the Compose network, not through that host port.

## Start

```bash
docker compose up -d
docker compose ps
```

Use `docker compose up -d --build backend` (or `frontend`) only after that
service's source or Dockerfile changed. A completed bake needs no rebuild:
`backend/animations` is a runtime read-only bind mount. The default image
excludes the 4.5 GB animation corpus so rebuilds stay small; see
`Docs/STORAGE.md`.

The backend healthcheck uses `/api/ready`; the frontend waits for it. First
boot can take a couple of minutes while torch imports and the T5 checkpoint
warms.

Verify:

```bash
curl -fsS http://localhost:8000/api/health | jq '.database, .t5_model, .clip_store'
curl -fsS http://localhost:8000/api/ready | jq .
curl -fsS http://localhost:8000/api/coverage | jq '{sentences, unique_glosses, covered_glosses, missing_glosses, dictionary}'
curl -fsS http://localhost:8000/avatar/model.vrm -o /dev/null -w '%{http_code}\n'
curl -fsS http://localhost:8000/animations/anim_rest.json -o /dev/null -w '%{http_code}\n'
curl -fsS http://localhost:5173/unity/index.html -o /dev/null -w '%{http_code}\n'
```

`/api/coverage` must report `covered_glosses == unique_glosses`, an empty
`missing_glosses`, and an empty `dictionary.missing_bakes`. The five rows in
`dictionary.no_landmarks` are genuine footage gaps, not bake failures. The
script is the deploy gate:

```bash
python backend/scripts/verify_live_coverage.py --base-url http://localhost:8000
```

Through the frontend proxy (the paths the browser actually uses):

```bash
curl -fsS http://localhost:5173/api/health | jq '.database'
curl -fsS http://localhost:5173/animations/anim_rest.json | jq 'keys'
curl -fsS http://localhost:5173/avatar/model.vrm -o /dev/null -w '%{http_code}\n'
```

Run one translation:

```bash
curl -fsS http://localhost:5173/api/translate \
  -H 'Content-Type: application/json' \
  -d '{"text":"i need water","use_rag":true,"top_k":5}' | jq '.glosses, .method'
```

Then confirm the row was persisted:

```bash
docker compose exec postgres psql -U isl_user -d isl_avatar \
  -c 'select count(*) from translation_history;'
```

### Measured on 2026-12-04 (this stack)

- `alembic_version = 005`; the entrypoint seeded 101 sentences and 4,795 signs
  on a fresh volume.
- `/api/ready` returned 200 with all six checks true; `/api/health` reported
  `database=connected`, `t5_model=loaded`, `clip_store=postgres`.
- A cold RAG translation through nginx took 11.8 s (models warmed, no Hugging
  Face download). `use_rag` ON and OFF produced identical glosses
  (`BUS LATE AGAIN`) with `method=t5_context` vs `method=t5`; both rows were
  persisted with a session id.
- `/animations/anim_rest.json`, `/avatar/model.vrm`, `/unity/index.html`,
  `/unity/Build/unity.wasm.unityweb`, `/clips/<uid>.mp4`, and
  `/clips_web/<uid>.mp4` all returned 200 through nginx.
- In the browser, the production build translated `help me`, selected Unity
  WebGL by default, and rendered the animating avatar with no console errors.

## Upgrade

```bash
git pull
docker compose up -d
```

Rebuild only the service whose source or Dockerfile changed:
`docker compose up -d --build backend` or `... frontend`. A completed bake needs
no rebuild because `backend/animations` is a runtime bind mount.

The entrypoint applies new migrations before uvicorn starts. Named volumes keep
the database and index cache. Migrations are forward-only; take a backup before
a major upgrade.

## Backup and restore

```bash
docker compose exec -T postgres pg_dump -U isl_user isl_avatar > isl_avatar.sql
docker compose exec -T postgres psql -U isl_user -d isl_avatar < isl_avatar.sql
```

Back up the `backend/models/` directory separately; it is not in git.

## Render

`render.yaml` creates the web service and a managed Postgres, injects
`DATABASE_URL` (normalised to `postgresql+asyncpg://`), and runs
`alembic upgrade head` in the start command.

Render does not have the local model directory. Provide a hosted checkpoint:

1. Upload a zip or tar of `backend/models/isl_gloss_t5/` somewhere reachable.
2. Set `T5_MODEL_URL` and, preferably, `T5_MODEL_SHA256`.
3. Set `ISL_REQUIRE_MODELS=1`.

The build command runs `backend/scripts/fetch_model_bundle.py` when
`T5_MODEL_URL` is set. If you leave it unset, the service stays on
`ISL_REQUIRE_MODELS=0` and is a degraded word-by-word deployment, not the full
RAG pipeline.

The frontend can be deployed as a static site (`npm run build`) with
`VITE_API_URL` pointing at the backend, or served by the Compose nginx image.
The same-origin proxy is preferred because the WebSocket and media routes then
need no extra CORS or URL configuration.

## Before exposing it publicly

This is an academic prototype. The baseline controls are described in
[`SECURITY.md`](SECURITY.md): docs off, explicit CORS, body caps, rate limiting,
API-key-gated read endpoints, WebSocket Origin checks, and loopback-bound
database/API ports. Before the public internet:

- Terminate TLS at nginx or an upstream proxy.
- Set `API_KEY` and `ALLOWED_ORIGINS`; keep `ENABLE_API_DOCS=0`.
- Change the database password (rotate an existing volume; see `SECURITY.md`)
  and keep port 5433 closed.
- Add a shared rate limiter at the reverse proxy if running more than one
  backend replica.
- Back up Postgres and the model directory.
- Monitor `/api/ready`, not `/api/health`, for load-balancer decisions.

## Troubleshooting

| Symptom | Check |
|---|---|
| `/api/ready` returns 503 | Read `checks` and `detail`; usually the database, T5 directory, or landmarks mount |
| Upload returns 413 | `client_max_body_size` in `frontend/nginx.conf` |
| Unity player 404 | `/unity/index.html` exists in the image; `/animations` and `/avatar` are proxied |
| Animations return HTML | nginx is missing the `/animations` or `/clips_web` proxy block |
| Migration loop | Database unreachable or credentials wrong; inspect `docker compose logs backend` |
| Voice is slow | Whisper is downloading; pre-populate `backend/models/faster-whisper-large-v3-turbo/` |
