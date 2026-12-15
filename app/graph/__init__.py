"""LangGraph orchestration package.

Exports are resolved lazily (PEP 562) so importing a leaf module such as
``app.graph.state`` never pulls in nodes/workflow and their worker imports,
which used to create an import cycle with ``app.research.web``.
"""
from importlib import import_module
from typing import Any

_EXPORTS = {
    "AgentState": "app.graph.state",
    "StudyGraphNodes": "app.graph.nodes",
    "DentalGraphNodes": "app.graph.nodes",
    "create_study_graph": "app.graph.workflow",
    "create_dental_graph": "app.graph.workflow",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module 'app.graph' has no attribute {name!r}")
    return getattr(import_module(_EXPORTS[name]), name)
