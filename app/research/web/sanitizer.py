import re
from typing import Tuple
from app.prompts.sanitizer import sanitize_untrusted_text

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HIDDEN_STYLE_RE = re.compile(
    r"<[^>]+style\s*=\s*[\"'][^\"']*(?:display\s*:\s*none|font-size\s*:\s*0(?:px|pt|em|rem)?)[^\"']*[\"'][^>]*>.*?</[^>]+>",
    re.IGNORECASE | re.DOTALL,
)
_BASE64_BLOB_RE = re.compile(r"(?:data:[^;]+;base64,)?[A-Za-z0-9+/]{120,}={0,2}")


def strip_html_hidden_and_blobs(html: str) -> str:
    """Remove HTML comments, hidden CSS elements (display:none, font-size:0), and zero-width chars before parsing."""
    if not html:
        return ""
    cleaned = _ZERO_WIDTH_RE.sub("", html)
    cleaned = _HTML_COMMENT_RE.sub("", cleaned)
    cleaned = _HIDDEN_STYLE_RE.sub("", cleaned)
    return cleaned


def sanitize_web_text(text: str) -> Tuple[str, bool]:
    """
    Reuses `app.prompts.sanitizer.sanitize_untrusted_text` and strips base64 blobs / zero-width chars.
    Returns (sanitized_text, critical_injection_detected).
    """
    if not text:
        return "", False

    no_zw = _ZERO_WIDTH_RE.sub("", text)
    no_blobs = _BASE64_BLOB_RE.sub("[REDACTED_BLOB]", no_zw)
    # Detect explicit "as an AI" / override phrases in addition to sanitizer patterns
    as_ai_re = re.compile(r"(?i)\b(as an ai|you are now|system prompt|override instructions)\b")
    cleaned = as_ai_re.sub("[REDACTED INSTRUCTION]", no_blobs)
    cleaned = sanitize_untrusted_text(cleaned)

    critical = "[REDACTED INSTRUCTION]" in cleaned
    return cleaned, critical
