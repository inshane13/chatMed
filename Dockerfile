# ==========================================
# STAGE 1: Dependencies (uv + locked requirements)
# ==========================================
FROM python:3.12.13-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Pin the uv binary so this layer only invalidates when we bump the version,
# never when upstream publishes a new release.
COPY --from=ghcr.io/astral-sh/uv:0.12.1 /uv /uvx /bin/

# The lockfile pins every dependency. Changing pyproject.toml alone (or any
# source file) does not re-resolve or re-download the dependency graph.
COPY requirements.lock.txt ./

# BuildKit cache mount persists downloaded wheels across builds, so even when
# the lockfile changes only new/changed packages are fetched.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-first-match \
    -r requirements.lock.txt

# ==========================================
# STAGE 2: Lightweight Runtime Context
# ==========================================
FROM python:3.12.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/chainlit/.cache/huggingface

WORKDIR /app

# Install curl for healthchecks (before switching to non-root user)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libxcb1 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Non-root secure runtime provisioning
RUN groupadd -g 1001 chainlit && \
    useradd -u 1001 -g chainlit -m -s /bin/bash chainlit

# Copy system packages from builder (uv installs to system Python with --system flag)
COPY --from=builder --chown=chainlit:chainlit /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder --chown=chainlit:chainlit /usr/local/bin/python3 /usr/local/bin/python3
COPY --from=builder --chown=chainlit:chainlit /usr/local/bin/python /usr/local/bin/python

# Copy app code and ensure proper ownership
COPY --chown=chainlit:chainlit . .

# Ensure chainlit user has write permissions to /app directory for Chainlit cache/config
RUN chown -R chainlit:chainlit /app

# Create and set permissions for HuggingFace cache directory
RUN mkdir -p /home/chainlit/.cache/huggingface && \
    chown -R chainlit:chainlit /home/chainlit/.cache

USER chainlit

EXPOSE 8000

# Strict Exec array format to preserve POSIX signals (PID 1 handler compliance)
CMD ["chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "8000"]