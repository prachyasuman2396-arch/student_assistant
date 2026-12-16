"""Gunicorn settings for the API (Phase 7.1). Every value can be overridden by env vars."""
import os

bind = os.getenv("BIND", "0.0.0.0:8000")
worker_class = "uvicorn_worker.UvicornWorker"
# Each worker loads the embedding and reranker models (about 3.7 GB RSS measured); size accordingly.
workers = int(os.getenv("WEB_CONCURRENCY", "2"))
# Streaming answers can take a while; a worker is only killed if it stops responding.
timeout = int(os.getenv("GUNICORN_TIMEOUT", "180"))
# On SIGTERM: stop accepting, let in-flight requests (including SSE streams) finish, then exit.
graceful_timeout = int(os.getenv("GRACEFUL_TIMEOUT", "30"))
keepalive = 5
# Recycle workers now and then to bound memory growth from long-running processes.
max_requests = int(os.getenv("GUNICORN_MAX_REQUESTS", "2000"))
max_requests_jitter = 200
accesslog = None  # requests are logged by the app's JSON logger with request ids
forwarded_allow_ips = os.getenv("FORWARDED_ALLOW_IPS", "127.0.0.1")

# Prometheus across workers: each worker writes its metrics to this directory and /metrics
# aggregates them (app/core/telemetry.py). Must be set before workers import prometheus_client.
os.environ.setdefault("PROMETHEUS_MULTIPROC_DIR", "/tmp/prometheus-multiproc")


def on_starting(server):
    import shutil

    path = os.environ["PROMETHEUS_MULTIPROC_DIR"]
    shutil.rmtree(path, ignore_errors=True)  # stale files from a previous run would be summed in
    os.makedirs(path, exist_ok=True)


def child_exit(server, worker):
    from prometheus_client import multiprocess

    multiprocess.mark_process_dead(worker.pid)
