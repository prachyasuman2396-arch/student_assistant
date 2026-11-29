from typing import Any

__all__ = ["WebWorker", "WebDailyCapExceededError"]


def __getattr__(name: str) -> Any:
    if name in ("WebWorker", "WebDailyCapExceededError"):
        from app.research.web import worker

        return getattr(worker, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
