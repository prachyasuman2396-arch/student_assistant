"""Memory package. Exports resolve lazily (PEP 562) so importing a leaf module such as
``app.memory.validation`` does not drag in the service layer and create import cycles."""
from importlib import import_module
from typing import TYPE_CHECKING, Any

_EXPORTS = {
    "MemoryService": "app.memory.service",
    "MemoryContext": "app.memory.retrieval",
    "NormalizedMemoryRetriever": "app.memory.retrieval",
    "NormalizedMemoryUpdater": "app.memory.update",
}

__all__ = ["MemoryService", "MemoryContext", "NormalizedMemoryRetriever", "NormalizedMemoryUpdater"]

if TYPE_CHECKING:
    from app.memory.retrieval import MemoryContext, NormalizedMemoryRetriever
    from app.memory.service import MemoryService
    from app.memory.update import NormalizedMemoryUpdater


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'app.memory' has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value
