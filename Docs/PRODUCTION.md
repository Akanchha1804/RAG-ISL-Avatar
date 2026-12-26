# ISL Avatar Translator: production deployment

## Release scope

The supported release is a Unity-only, same-origin, English/Hindi speech/text
research prototype. Recorded-source motion and experimental gloss composition
must not be advertised as native-validated fluent ISL or as a replacement for a
qualified interpreter. The web UI explicitly identifies that limitation. Do not
perform high-stakes translation with it.

Public release is contingent on documented dataset/VRM/recording licence and
consent clearance, independent native ISL review (including alphabet and
non-manual features), and accessibility and Deaf-user comprehension studies.
Coverage or motion similarity does not provide these approvals. Do not
publish the reference videos outside the authorized research scope.

## Deploy on a Linux host with Docker Compose 2.24.4+

Plan sufficient CPU and memory for RAG + T5 + Hindi MT + Whisper, preferably
16 GB RAM dedicated to the application, and disk capacity for the images,
immutable model bundle, checked-in animations and retained data. On the Windows
project machine, follow AGENTS.md storage floors before building.

1. Clone the reviewed commit and make all tracked Unity WebGL assets, baked JSON,
   landmark corpus and sentence mapping available. Keep the full pretrained
   T5 checkpoint at backend/models/isl_gloss_t5 and Whisper weights at
   backend/models/faster-whisper-large-v3-turbo (not in git). Verify their
   checksums against your trusted release bundle. The Docker build caches the
   small retrieval and Hindi models; production startup is offline.
2. For a **new** database, copy .env.production.example to
   .env.production; generate independent random hex secrets (e.g.
   openssl rand -hex 32) for POSTGRES_PASSWORD and API_KEY. Set ALLOWED_ORIGINS
   to the exact public HTTPS origin. Never share or commit this file. Restrict
   filesystem permissions to the operator. Existing databases must retain their
   password or undergo a separately authorized, backed-up credential rotation.
3. Validate composition and asset availability:

       python scripts/check_release_assets.py
       docker compose --env-file .env.production -f docker-compose.yml -f docker-compose.production.yml config -q

4. Build the two images and start the stack:

       docker compose --env-file .env.production -f docker-compose.yml -f docker-compose.production.yml build backend frontend
       docker compose --env-file .env.production -f docker-compose.yml -f docker-compose.production.yml up -d --no-build
       docker compose --env-file .env.production -f docker-compose.yml -f docker-compose.production.yml ps

   Migrations run before serving; missing/failed models, database connection or
   canonical clip coverage leave the release unready. PostgreSQL and API have
   no host-published ports. Only the frontend loopback port (8080 by default)
   is published. Existing development stacks need not be changed.
5. Use a separately configured HTTPS reverse proxy with the domain you control.
   Example host Caddy configuration (install/manage Caddy separately):

       isl.example.org {
           reverse_proxy 127.0.0.1:8080
           header Strict-Transport-Security "max-age=31536000"
       }

   Firewall access to internal service ports, permit only HTTPS and certificate
   issuance. Configure DNS/certificate, proxy max body 11 MB, bounded timeouts
   and rate limiting per real client at the edge; the backend has its own caps.
   Nginx does not trust unsolicited X-Forwarded-For, and the backend is private
   in the production network. Keep frontend and Unity player same-origin.

## Verify before exposure

Run scripts/smoke_production.py from the backend virtual environment against the private staging URL. Supply the configured HTTPS origin with --origin when testing through localhost. The optional --audio accepts a synthetic or approved test WAV.

- GET /api/health is diagnostic; GET /api/ready must return HTTP 200 with
  every check true (DB, assets, RAG, T5, Hindi MT and STT).
- GET /api/history, /api/sessions, /api/ratings/summary,
  /api/evaluation/runs must reject requests without the admin key. Do not put
  the key in a frontend bundle. Limit admin network access.
- Translate "congratulations", "help me", "food", "good morning" and "सुप्रभात";
  watch playback/front/side, check unsupported word warnings, compare reference
  videos where authorized. Test microphone over HTTPS, then keyboard and mobile.
- Verify production does not expose the retired Unity builds or QA pages. A
  new frontend build copies only the selected WebGL player and candidate mesh.
- Run backend pytest, frontend npm ci, npm run lint, npm test and npm run build,
  Docker smoke checks and the registered CI workflow on the exact release commit.
  Do not claim CI passes based on a local test alone. Check dependencies using
  vulnerability scanning before exposure.
- Load-test from an authorized staging client at representative concurrency,
  check memory/CPU, response and clip loading; single-worker inference is the
  initial supported deployment. Do not scale blindly without external rate
  limits and model memory budgeting.

## Data and operational safety

Production never persists translation text/audio history; public feedback
is off by default. Feedback is separate from independent signer validation.
If the team elects to enable feedback, disclose that submitted text, glosses
and score are stored, obtain informed consent, establish a retention period and
verified deletion process, and switch both application/backend feedback flags
together at build time. Do not retain sensitive input. Local demo history
requires explicit opt-in. Existing research history is unchanged, not purged.

Back up PostgreSQL before any release or migration, encrypt backups and restrict
access. Test restore into a **separate** database, not the live one. Keep the
previous image tags, source commit, compatible asset bundle and migration
revision. On failure, stop routing traffic, deploy the previous compatible images
and assets, and restore a verified backup only with operator approval. Never
remove volumes or old images as an automatic release step. Monitor health,
readiness, CPU/RAM, request latency and 4xx/5xx; avoid logging request contents.

The older Render backend blueprint is not a complete Unity deployment and
must not be used as a substitute for this verified same-origin stack.
