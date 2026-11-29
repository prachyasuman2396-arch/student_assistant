import abc
from typing import List, Optional
import httpx
from app.core.config import settings
from app.core.logging import logger
from app.research.web.schemas import WebSearchHit


class SearchProvider(abc.ABC):
    @property
    @abc.abstractmethod
    def name(self) -> str:
        pass

    @abc.abstractmethod
    async def search(self, query: str, max_results: int = 5) -> List[WebSearchHit]:
        pass


class TavilySearchProvider(SearchProvider):
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.TAVILY_API_KEY

    @property
    def name(self) -> str:
        return "tavily"

    async def search(self, query: str, max_results: int = 5) -> List[WebSearchHit]:
        if not self.api_key:
            return []
        async with httpx.AsyncClient(timeout=15.0) as client:
            try:
                res = await client.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": self.api_key,
                        "query": query,
                        "search_depth": "advanced",
                        "include_answer": False,
                        "max_results": max_results,
                    },
                )
                res.raise_for_status()
                return [
                    WebSearchHit(
                        url=item.get("url", ""),
                        title=item.get("title", ""),
                        snippet=item.get("content", ""),
                        search_provider=self.name,
                    )
                    for item in res.json().get("results", [])
                    if item.get("url")
                ]
            except Exception as e:
                logger.warning(f"TavilySearchProvider error: {e}")
                return []


class BraveSearchProvider(SearchProvider):
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.BRAVE_SEARCH_API_KEY

    @property
    def name(self) -> str:
        return "brave"

    async def search(self, query: str, max_results: int = 5) -> List[WebSearchHit]:
        if not self.api_key:
            return []
        async with httpx.AsyncClient(timeout=15.0) as client:
            try:
                res = await client.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    params={"q": query, "count": max_results},
                    headers={"X-Subscription-Token": self.api_key, "Accept": "application/json"},
                )
                res.raise_for_status()
                results = res.json().get("web", {}).get("results", [])
                return [
                    WebSearchHit(
                        url=item.get("url", ""),
                        title=item.get("title", ""),
                        snippet=item.get("description", ""),
                        search_provider=self.name,
                    )
                    for item in results
                    if item.get("url")
                ]
            except Exception as e:
                logger.warning(f"BraveSearchProvider error: {e}")
                return []


class SerperSearchProvider(SearchProvider):
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.SERPER_API_KEY

    @property
    def name(self) -> str:
        return "serper"

    async def search(self, query: str, max_results: int = 5) -> List[WebSearchHit]:
        if not self.api_key:
            return []
        async with httpx.AsyncClient(timeout=15.0) as client:
            try:
                res = await client.post(
                    "https://google.serper.dev/search",
                    headers={"X-API-KEY": self.api_key, "Content-Type": "application/json"},
                    json={"q": query, "num": max_results},
                )
                res.raise_for_status()
                return [
                    WebSearchHit(
                        url=item.get("link", ""),
                        title=item.get("title", ""),
                        snippet=item.get("snippet", ""),
                        search_provider=self.name,
                    )
                    for item in res.json().get("organic", [])
                    if item.get("link")
                ]
            except Exception as e:
                logger.warning(f"SerperSearchProvider error: {e}")
                return []


def get_search_provider(name: Optional[str] = None) -> SearchProvider:
    choice = (name or settings.WEB_WORKER_SEARCH_PROVIDER).lower().strip()
    if choice == "brave":
        return BraveSearchProvider()
    if choice == "serper":
        return SerperSearchProvider()
    return TavilySearchProvider()
