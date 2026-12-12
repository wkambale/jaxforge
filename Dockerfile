# Hardened non-root sandbox runtime image for jaxforge DockerSandboxBackend.
# Build locally with: docker build -t jaxforge-sandbox:latest .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    XLA_PYTHON_CLIENT_PREALLOCATE=false

RUN pip install --no-cache-dir \
    "jax>=0.4.25" \
    "flax>=0.9.0" \
    "optax>=0.2.0" \
    "numpy>=1.24.0"

RUN useradd --create-home --uid 65532 --shell /usr/sbin/nologin sandbox

WORKDIR /workspace
USER 65532:65532
