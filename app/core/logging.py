import json
import logging
import sys
from datetime import datetime, timezone


class SafeLogFilter(logging.Filter):
    """Filter that masks sensitive tokens, API keys, and authorization headers."""
    SENSITIVE_KEYS = ("api_key", "token", "password", "authorization", "secret")

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            # Mask potential bearer tokens or generic keys
            for word in record.msg.split():
                if any(k in word.lower() for k in self.SENSITIVE_KEYS) and "=" in word:
                    parts = word.split("=", 1)
                    record.msg = record.msg.replace(word, f"{parts[0]}=***MASKED***")
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line: timestamp, level, logger, message, request id, a hash of the
    user id (never the id itself), trace/span ids, and the exception if any."""

    def format(self, record: logging.LogRecord) -> str:
        from app.core.request_context import current_log_user, get_request_id
        from app.core.telemetry import current_trace_ids

        trace_id, span_id = current_trace_ids()
        out = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": get_request_id() if get_request_id() != "unknown" else None,
            "user": current_log_user(),
            "trace_id": trace_id or None,
            "span_id": span_id or None,
        }
        if record.exc_info:
            out["exception"] = self.formatException(record.exc_info)
        return json.dumps({k: v for k, v in out.items() if v is not None}, default=str)


def setup_logging(debug: bool = False) -> logging.Logger:
    level = logging.DEBUG if debug else logging.INFO
    logger = logging.getLogger("study_agent")
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        import os

        if os.getenv("LOG_FORMAT", "json").lower() == "json":
            handler.setFormatter(JsonFormatter())
        else:
            handler.setFormatter(logging.Formatter(
                fmt="%(asctime)s [%(levelname)s] [%(name)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
        handler.addFilter(SafeLogFilter())
        logger.addHandler(handler)

    return logger


logger = setup_logging()
