# syntax=docker/dockerfile:1
# Images (build with --target):
#   api          FastAPI under gunicorn; no Chromium, no docling (small)
#   worker       Celery ingestion/consolidation workers and beat; adds docling
#   api-browser  api + Playwright/Chromium, only if WEB_WORKER_PLAYWRIGHT_ENABLED=true
# Model weights (BGE-M3, reranker) are NOT baked in: they live on the shared /models volume
# (HF_HOME), downloaded once by `make models` or on first start.

# python:3.12-slim, pinned by digest (update deliberately: docker buildx imagetools inspect python:3.12-slim)
ARG PYTHON_IMAGE=python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

FROM ${PYTHON_IMAGE} AS builder
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libpq-dev \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock requirements-ingest.lock requirements-browser.lock /build/
# CPU-only torch: the containers run inference on CPU, and the default Linux torch wheel pulls
# several GB of CUDA libraries (nvidia-*, triton) that would never be used. Same torch version
# as the lock, from PyTorch's CPU wheel index; the CUDA packages are left out.
RUN python -m venv /opt/venv \
    && TORCH_VERSION="$(grep -E '^torch==' /build/requirements.lock | cut -d= -f3)" \
    && /opt/venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VERSION}" \
    && grep -vE '^(nvidia-|cuda-|triton==)' /build/requirements.lock > /build/requirements.cpu.lock \
    && /opt/venv/bin/pip install -r /build/requirements.cpu.lock

FROM builder AS builder-ingest
# docling depends on torch too: keep the CPU build, skip the CUDA packages.
RUN grep -vE '^(nvidia-|cuda-|triton==|torch==)' /build/requirements-ingest.lock > /build/requirements-ingest.cpu.lock \
    && /opt/venv/bin/pip install -r /build/requirements-ingest.cpu.lock

FROM builder AS builder-browser
RUN /opt/venv/bin/pip install -r /build/requirements-browser.lock

FROM ${PYTHON_IMAGE} AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/models UPLOAD_STORAGE_DIR=/app/uploads
RUN apt-get update && apt-get install -y --no-install-recommends libpq5 curl tini \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app \
    && mkdir -p /app/uploads /models && chown -R app:app /app /models
WORKDIR /app
COPY --chown=app:app alembic.ini ./
COPY --chown=app:app alembic ./alembic
COPY --chown=app:app app ./app
COPY --chown=app:app gunicorn.conf.py ./
# tini reaps children and forwards SIGTERM, so gunicorn/celery shut down gracefully.
ENTRYPOINT ["/usr/bin/tini", "--"]

FROM runtime AS api
COPY --from=builder /opt/venv /opt/venv
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=120s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/live || exit 1
CMD ["gunicorn", "app.main:app", "-c", "gunicorn.conf.py"]

FROM runtime AS worker
COPY --from=builder-ingest /opt/venv /opt/venv
USER app
CMD ["celery", "-A", "app.workers.celery_app", "worker", "-Q", "ingestion,dlq", "--loglevel=info"]

FROM runtime AS api-browser
COPY --from=builder-browser /opt/venv /opt/venv
ENV PLAYWRIGHT_BROWSERS_PATH=/ms-playwright
RUN playwright install --with-deps chromium && chown -R app:app /ms-playwright
USER app
EXPOSE 8000
CMD ["gunicorn", "app.main:app", "-c", "gunicorn.conf.py"]
