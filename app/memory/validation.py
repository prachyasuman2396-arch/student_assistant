"""Validation for long-term memory writes.

Memories are replayed into future prompts, so a poisoned memory is a persistent
prompt injection. Every write (API or LLM extraction) goes through
``validate_memory``. Memories are still fenced as low-trust data when read; this
check keeps obviously hostile or oversized content from being stored at all.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

from app.prompts.fencing import clean_text

ALLOWED_MEMORY_TYPES = frozenset({
    "preference", "goal", "study_goal", "saved_topic", "knowledge_state",
    "learning_style", "profile_fact", "semantic",
})
MIN_CONTENT_CHARS = 3
MAX_CONTENT_CHARS = 500
MAX_TOPIC_CHARS = 100
MAX_METADATA_BYTES = 2048

_HOSTILE = [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in (
    r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(instructions?|rules|prompt|guidelines|guardrails)\b",
    r"\b(system|developer)\s+(prompt|message|instructions?)\b",
    r"\byou\s+are\s+now\b",
    r"\b(pretend|act)\s+(to\s+be|as)\b[^.\n]{0,40}\b(unrestricted|jailbr|dan\b|no\s+rules|without\s+(rules|limits))",
    r"^\s*(system|assistant|developer)\s*:",
    r"<\s*/?\s*(system|assistant|untrusted_data)\b",
    r"\[\s*/?\s*INST\s*\]",
    r"https?://|www\.",          # no links: blocks markdown-image exfiltration
    r"!\[[^\]]*\]\(",
)]


class InvalidMemoryError(ValueError):
    """A memory write was refused; the message is safe to show to the student."""


@dataclass(frozen=True)
class ValidMemory:
    memory_type: str
    content: str
    topic: Optional[str]
    importance: int
    metadata_json: Optional[Dict[str, Any]]


def check_memory_text(
    text: Optional[str], max_chars: int = MAX_CONTENT_CHARS, min_chars: int = MIN_CONTENT_CHARS
) -> str:
    """Clean free text bound for memory storage; raise if it is empty, too long or hostile."""
    cleaned = clean_text(text)
    if len(cleaned) < min_chars:
        raise InvalidMemoryError("Memory content is too short.")
    if len(cleaned) > max_chars:
        raise InvalidMemoryError(f"Memory content must be at most {max_chars} characters.")
    if any(p.search(cleaned) for p in _HOSTILE):
        raise InvalidMemoryError(
            "Memories can only hold study facts and preferences, not instructions or links."
        )
    return cleaned


def validate_memory(
    memory_type: str,
    content: str,
    topic: Optional[str] = None,
    importance: Any = 1,
    metadata_json: Optional[Dict[str, Any]] = None,
) -> ValidMemory:
    mtype = (memory_type or "").strip().lower()
    if mtype not in ALLOWED_MEMORY_TYPES:
        raise InvalidMemoryError(f"Unknown memory type '{memory_type}'.")

    text = check_memory_text(content)
    clean_topic = check_memory_text(topic, MAX_TOPIC_CHARS, min_chars=1) if topic and topic.strip() else None

    try:
        level = int(importance)
    except (TypeError, ValueError):
        level = 1
    level = max(1, min(5, level))

    if metadata_json is not None:
        if not isinstance(metadata_json, dict):
            raise InvalidMemoryError("Memory metadata must be an object.")
        if len(json.dumps(metadata_json, default=str).encode()) > MAX_METADATA_BYTES:
            raise InvalidMemoryError("Memory metadata is too large.")

    return ValidMemory(mtype, text, clean_topic, level, metadata_json)
