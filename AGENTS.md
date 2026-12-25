# AGENTS.md - Permanent Storage and Operations Rules

These rules apply to every session working in `D:\FY PROJECT` (`D:\fyproject`
is a junction to the same tree). Read this before any storage-heavy operation:
Docker build, image pull, model download, animation bake, dataset extraction,
or bulk file copy.

If a task would cross a hard floor below, stop starting new work and report the
measured values. Never delete user data, images, volumes, databases, models,
virtualenvs, or baked clips just to make a task fit.

## 1. Disk floors and monitoring

| Drive | Warning | Stop starting new heavy tasks |
|---|---:|---:|
| `C:` | < 30 GB free | < 15 GB free |
| `D:` | < 60 GB free | < 50 GB free |

Preflight (read-only; writes one CSV row and may write an alert):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\storage_guard.ps1
```

Long-running build/bake monitor (samples every 30 s; `-WriteStopFlag` lets
`SignBake` stop between clips instead of being killed mid-write):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\storage_guard.ps1 `
  -Mode monitor -DurationMinutes 240 -WriteStopFlag
```

Logs: `.storage-logs\storage-guard-YYYYMMDD.csv` and `alert-*.txt`.
Clear a stop flag only after the disk pressure is resolved:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\storage_guard.ps1 -ClearStopFlag
```

Do not run the monitor's hard-stop option against a bake. The bake checks the
`STOP` flag between clips and restores the rig in `finally`.

## 2. Docker storage

### Current and target locations

- Current data disk: `C:\Users\user\AppData\Local\Docker\wsl\disk\docker_data.vhdx`.
- Approved Phase 2 target: `D:\Docker\DockerDesktopWSL\disk\docker_data.vhdx`
  (Docker Desktop appends `DockerDesktopWSL` to the selected `D:\Docker`).
- The WSL data disk is separate from the small `docker-desktop` distro disk.
  `wsl --manage --move` does not move the data disk; use Docker Desktop's
  **Settings -> Resources -> Advanced -> Disk image location**.

### Build cache

- `C:\Users\user\.docker\daemon.json` sets BuildKit GC to **10 GB**
  (`defaultKeepStorage`). It takes effect at the next engine restart.
- Verify with `docker buildx du` and `docker system df`. If GC does not enforce
  the target, use a cache-only prune (`docker buildx prune --keep-storage 10GB`)
  during a maintenance window.
- **Never** run `docker system prune --volumes`, `docker volume prune`, or the
  Docker Desktop **"Reclaim ... safely"** button. They can remove images,
  containers, volumes, and databases.
- Preserve every existing image, container, volume, network, and PostgreSQL
  database unless the user explicitly approves a specific removal.

### Rebuild policy

| Change | Command |
|---|---|
| No image change; just start/restart | `docker compose up -d` |
| Backend Python source | `docker compose up -d --build backend` |
| Frontend source | `docker compose up -d --build frontend` |
| `backend/requirements.txt` or `backend/Dockerfile` | `docker compose build backend` then `docker compose up -d` |
| A bake completed | **No rebuild.** `backend/animations` is mounted read-only at runtime. |
| Troubleshooting | `--no-cache` / `--pull` only with a stated reason and a storage preflight. |

The default backend image intentionally excludes `backend/animations`,
`backend/models`, `backend/index`, `backend/clips_web`, tests, and virtualenvs.
Do not add them back to the build context. For a deployment that cannot mount
the animation corpus, build the optional image:

```powershell
docker build -f docker/Dockerfile.animations -t islprod-backend:with-animations backend/animations
```

Before and after any controlled build, record:

```powershell
docker system df
docker buildx du
Get-Item 'C:\Users\user\AppData\Local\Docker\wsl\disk\docker_data.vhdx' |
  Select-Object FullName,@{n='GB';e={[math]::Round($_.Length/1GB,2)}}
```

## 3. Animation bake rules

- Bake temp root: `D:\FY PROJECT\.bake-temp` (override with `ISL_TEMP_DIR`).
- Python bake scripts use `ISL_MediaPipe\scripts\bake_temp.py`
  (`bake_workspace`), which writes a 5-minute heartbeat and removes the
  workspace on normal exit, exception, or Ctrl+C.
- Clean abandoned workspaces older than 24 hours (heartbeat-aware):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\cleanup-bake-temp.ps1 -WhatIf
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\cleanup-bake-temp.ps1
```

- `SignBake.cs` validates the avatar before touching outputs, writes each clip
  to `anim_<name>.json.tmp` and atomically replaces the final file, and only
  prunes stale `anim_*.json` after a complete successful full bake. A failed or
  cancelled run leaves all previous valid animations in place. Pruning requires
  both bake source folders and at least one successful clip (`baked > 0`), and
  always keeps `anim_rest.json`, which comes from
  `backend/make_idle_pose.py` rather than a landmark/gloss source.
- `SignBake` stops scheduling new clips if `D:` has < 50 GB free, `C:` has
  < 15 GB free, or `.storage-logs\STOP` exists.
- Do not rerun the completed full bake. Validate changes with
  `ISL_BAKE_CLIPS=<clip>` / `SignBake.BakeSelected` and a small selected set.
- Never delete `backend/animations`, `fingerspell_*` clips, or the host model
  directories to reclaim space.

## 4. OpenCode's own storage

Measured 2026-12-09 under `C:\Users\user\.local\share\opencode`:

- Total ~1.5 GB.
- `snapshot\` ~1.22 GB (four internal Git object stores; the largest is a
  ~1.21 GB snapshot of this project, mostly animation/landmark JSONs).
- `opencode.db` ~235 MB plus `opencode.db-wal` ~17 MB.
- `log\opencode.log` ~23.5 MB; `tool-output\` < 1 MB.

Rules:

- Do not delete `opencode.db`, the WAL, session history, or snapshot stores
  without explicit approval. Snapshots power `/undo` file restoration.
- `snapshots: false` in `opencode.json(c)` stops future filesystem capture but
  does not delete existing snapshots, and it disables file restore for undo.
  Only set it with the user's approval.
- Do not truncate logs while the OpenCode service is running.
- The snapshot store is sensitive: it can contain full tracked-file contents.

## 5. Changes, backups, and approval

- Phase 1 backups (2026-12-09): `D:\Archive\phase1-backups-2026-12-09\`.
- Docker migration/backup inventory: `D:\Archive\docker-migration-2026-12-09\`.
- Full plan: `D:\Archive\storage-management-plan-2026-12-09.md`.
- Runbook: `Docs\STORAGE.md`.

Do not perform any of the following without separate explicit approval:

- Move the Docker data disk or restart the Docker engine/Desktop.
- Rebuild an image, pull a large image, or prune caches.
- Rerun the completed full bake.
- Delete images, containers, volumes, databases, models, datasets,
  virtualenvs, package caches, agent history, Autodesk data, or baked clips.
- Modify system files, disable hibernation, or change project architecture.
- Delete Windows-managed staging such as `C:\$WinREAgent` or
  `C:\Windows\SoftwareDistribution`, or `hiberfil.sys`/`swapfile.sys`, to
  reclaim space. These are OS-managed and change on their own; hibernation or
  pagefile changes need explicit approval.

Preserve `UnityDocumentation.zip`, all Docker images/volumes, PostgreSQL data,
Hugging Face models/datasets, `backend\animations`, and source/venvs.
