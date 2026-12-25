# ── youtube-auto-dub: Docker image ─────────────────────────────────────────
# Build:  docker build -t youtube-auto-dub .
# Run:    docker run --gpus all -v "$(pwd)/output:/app/output" youtube-auto-dub <URL>

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

# Install system deps: FFmpeg + build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps (layer caching)
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir -e ".[ambient,dashboard]" 2>/dev/null || pip install --no-cache-dir -e .

# Copy source
COPY youtube_auto_dub/ youtube_auto_dub/
COPY dashboard/ dashboard/

# Re-install to register console scripts
RUN pip install --no-cache-dir -e ".[ambient,dashboard]" 2>/dev/null || pip install --no-cache-dir -e .

ENTRYPOINT ["youtube-auto-dub"]

# ── GPU variant ────────────────────────────────────────────────────────────
FROM base AS gpu

RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

ENTRYPOINT ["youtube-auto-dub"]