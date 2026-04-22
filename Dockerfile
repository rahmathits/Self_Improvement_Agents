# ─────────────────────────────────────────────────────────────
# EDA OpenEnv — Round 2 Dockerfile
# Self-Improving Agent with Curriculum, Memory, Expert & Injection Detection
# ─────────────────────────────────────────────────────────────

FROM python:3.11-slim

LABEL maintainer="EDA OpenEnv"
LABEL description="Self-improving RL environment for EDA — OpenEnv Hackathon Round 2"

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONPATH="/app"
ENV API_BASE_URL="https://router.huggingface.co/v1"
ENV MODEL_NAME=""

WORKDIR /app

# System dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends git curl && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# ── Core files ───────────────────────────────────────────────
COPY models.py          .
COPY pipeline.py        .
COPY grader.py          .
COPY openenv.yaml       .
COPY client.py          .
COPY inference.py       .
COPY compare.py         .

# ── Round 2: Self-improvement components ─────────────────────
COPY self_improvement/  ./self_improvement/

# ── Environment server ────────────────────────────────────────
COPY server/            ./server/
COPY tools/             ./tools/

# Init files
RUN touch __init__.py && \
    touch server/__init__.py && \
    touch self_improvement/__init__.py

RUN mkdir -p /app/data /app/results

# Healthcheck
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]