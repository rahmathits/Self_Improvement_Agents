# ─────────────────────────────────────────────────────────────
# EDA OpenEnv — Optimized Fast Build Dockerfile
# ─────────────────────────────────────────────────────────────

FROM python:3.11-slim

LABEL maintainer="EDA OpenEnv"
LABEL description="Self-improving RL environment for EDA — OpenEnv Hackathon Round 2"

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONPATH="/app"
ENV API_BASE_URL="https://router.huggingface.co/v1"
ENV MODEL_NAME=""
ENV ENABLE_WEB_INTERFACE=true

WORKDIR /app

# 🚀 Install system deps (added build tools for faster wheels fallback)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        git curl build-essential && \
    rm -rf /var/lib/apt/lists/*

# 🚀 Copy requirements first (for caching)
COPY requirements.txt .

# 🚀 Install Python deps (optimized)
RUN pip install --upgrade pip && \
    pip install --prefer-binary --no-cache-dir -r requirements.txt

# ── Copy app code AFTER deps (keeps cache intact) ─────────────
COPY models.py          .
COPY pipeline.py        .
COPY grader.py          .
COPY openenv.yaml       .
COPY client.py          .
COPY inference.py       .
COPY compare.py         .

COPY self_improvement/  ./self_improvement/
COPY server/            ./server/
COPY tools/             ./tools/

# Init files
RUN touch __init__.py && \
    touch server/__init__.py && \
    touch self_improvement/__init__.py

# Create runtime dirs
RUN mkdir -p /app/data /app/results

# Healthcheck
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]