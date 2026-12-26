# 3.12: numpy 2.5.4 (see requirements.txt) requires >=3.12, so a 3.11 base
# image fails the install step outright.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

WORKDIR /app

# CPU torch and faiss link against the OpenMP runtime. Install it explicitly
# rather than relying on it arriving transitively; python:slim is minimal.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Security-patched build/install tools; retain exact CPU runtime.
RUN python -m pip install --no-cache-dir pip==26.2 setuptools==84.1.0

# CPU-only torch first (much smaller than CUDA wheels); keep index for resolution
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    && python -m pip check

# Bake the two Hub models the pipeline would otherwise download on the first
# request. Measured on a cold container: the MiniLM download alone blocked a
# translate call for minutes and made an offline host unusable. The large
# weights (Flan-T5, Whisper) are mounted from backend/models instead; these are
# small text encoders that belong in the image.
#
# HF_HUB_DISABLE_XET: the Xet transport stalled in this image; plain HTTP
# downloads succeeded.
ENV HF_HOME=/opt/hf-cache \
    HF_HUB_DISABLE_XET=1

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" \
    && python -c "from transformers import MarianTokenizer, MarianMTModel; n='Helsinki-NLP/opus-mt-hi-en'; MarianTokenizer.from_pretrained(n); MarianMTModel.from_pretrained(n)"

# Create the runtime user and writable directories before copying the source.
# COPY --chown then owns the app tree directly; a recursive chown after the
# copy would create a second full-size layer on every source change.
RUN useradd --create-home --uid 1000 appuser \
    && install -d -o appuser -g appuser \
       /data/ISL_MediaPipe/output_landmarks /app/landmarks /app/index \
       /app/models/isl_gloss_t5 /app/animations /app/clips_web \
    && chown -R appuser:appuser /opt/hf-cache

COPY --chown=appuser:appuser backend/ .

# The VRM avatar lives outside backend/, so the repo layout paths.py resolves
# first is absent here; carry a copy at the backend-local fallback path or
# /avatar/model.vrm 404s and the web viewport renders no avatar.
COPY --chown=appuser:appuser ["ISL-3D Avatar/Assets/model_isl.vrm", "./avatar/model_isl.vrm"]

# paths.py: DATA_DIR/ISL_MediaPipe/... primary; BACKEND_DIR/* fallback when DATA_DIR unset
# Compose sets DATA_DIR=/data and mounts landmarks/mapping there.
ENV DATA_DIR=/data \
    PYTHONUNBUFFERED=1 \
    ISL_WARMUP_MODELS=1

RUN chmod +x /app/docker-entrypoint.sh

USER appuser

EXPOSE 8000

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header", "--ws-max-size", "16777216", "--ws-ping-interval", "20", "--ws-ping-timeout", "20"]
