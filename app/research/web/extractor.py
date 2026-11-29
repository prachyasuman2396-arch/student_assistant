import re
from html.parser import HTMLParser
from typing import Optional
from app.core.logging import logger


class _SimpleHTMLTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self._skip = False
        self._parts = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() in ("script", "style", "noscript"):
            self._skip = True

    def handle_endtag(self, tag):
        if tag.lower() in ("script", "style", "noscript"):
            self._skip = False

    def handle_data(self, data):
        if not self._skip and data.strip():
            self._parts.append(data.strip())

    def get_text(self) -> str:
        return " ".join(self._parts)


def extract_main_content(html: str) -> Optional[str]:
    """
    Extract main article/guideline body via `trafilatura.extract`
    (with clean HTMLParser fallback if trafilatura is unavailable).
    """
    if not html or not html.strip():
        return None

    try:
        import trafilatura
        extracted = trafilatura.extract(
            html,
            include_tables=False,
            include_links=False,
            favor_recall=True,
        )
        return extracted.strip() if extracted and extracted.strip() else None
    except ImportError:
        logger.debug("trafilatura not installed; using stdlib HTMLParser fallback.")
        parser = _SimpleHTMLTextExtractor()
        parser.feed(html)
        text = re.sub(r"\s+", " ", parser.get_text()).strip()
        return text if text else None
