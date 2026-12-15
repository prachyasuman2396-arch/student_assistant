"""Token-budgeted conversation history for the planner and workers.

Recent turns are kept verbatim (newest first, each capped) until the budget is used;
older turns are summarized as a one-line list of what the student asked, so long
conversations keep their topic without blowing the context window. No LLM call: this
runs on every turn and must be cheap and deterministic.
"""
from typing import Any, Dict, List

from app.core.budget import estimate_tokens

PER_MESSAGE_CHARS = 1200
SUMMARY_CHARS = 80


def build_history_context(messages: List[Dict[str, Any]], max_tokens: int) -> str:
    """``messages`` are the turns before the current question, oldest first."""
    turns = [m for m in messages if m.get("role") in ("user", "assistant") and m.get("content")]
    if not turns or max_tokens <= 0:
        return ""

    summary_budget = max_tokens // 4
    recent: List[str] = []
    used = 0
    cut = len(turns)
    for idx in range(len(turns) - 1, -1, -1):
        m = turns[idx]
        content = " ".join(str(m["content"]).split())
        if len(content) > PER_MESSAGE_CHARS:
            content = content[:PER_MESSAGE_CHARS] + " ..."
        line = f"{'Student' if m['role'] == 'user' else 'Assistant'}: {content}"
        cost = estimate_tokens(line) + 1
        if used + cost > max_tokens - summary_budget:
            break
        recent.append(line)
        used += cost
        cut = idx
    recent.reverse()

    parts: List[str] = []
    older_questions = [" ".join(str(m["content"]).split())[:SUMMARY_CHARS] for m in turns[:cut] if m["role"] == "user"]
    if older_questions:
        summary = "Earlier in this conversation the student asked about: "
        remaining = summary_budget * 4 - len(summary)
        items: List[str] = []
        for q in reversed(older_questions):  # most recent of the older ones first
            if remaining - len(q) - 2 < 0:
                break
            items.append(q)
            remaining -= len(q) + 2
        if items:
            parts.append(summary + "; ".join(reversed(items)))
    parts.extend(recent)
    return "\n".join(parts)
