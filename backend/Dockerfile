# 3.12: numpy 2.5.4 (see requirements.txt) requires >=3.12, so a 3.11 base
# image fails the install step outright.
FROM python:3.12-slim

WORKDIR /app

# CPU torch and faiss link against the OpenMP runtime. Install it explicitly
# rather than relying on it arriving transitively; python:slim is minimal.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch first (much smaller than CUDA wheels); keep index for resolution
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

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
    && python -c "from transformers import AutoTokenizer, AutoModelForSeq2SeqLM; n='Helsinki-NLP/opus-mt-hi-en'; AutoTokenizer.from_pretrained(n); AutoModelForSeq2SeqLM.from_pretrained(n)"

COPY backend/ .

# The VRM avatar lives outside backend/, so the repo layout paths.py resolves
# first is absent here; carry a copy at the backend-local fallback path or
# /avatar/model.vrm 404s and the web viewport renders no avatar.
COPY ["ISL-3D Avatar/Assets/model_isl.vrm", "./avatar/model_isl.vrm"]

# paths.py: DATA_DIR/ISL_MediaPipe/... primary; BACKEND_DIR/* fallback when DATA_DIR unset
# Compose sets DATA_DIR=/data and mounts landmarks/mapping there.
ENV DATA_DIR=/data \
    PYTHONUNBUFFERED=1 \
    ISL_WARMUP_MODELS=1

# Migrations run as the app user, so the writable cache/model dirs must be
# owned by it. /data is mounted read-only.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /data/ISL_MediaPipe/output_landmarks /app/landmarks /app/index /app/models/isl_gloss_t5 \
    && chown -R appuser:appuser /app /opt/hf-cache \
    && chmod +x /app/docker-entrypoint.sh

USER appuser

EXPOSE 8000

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
