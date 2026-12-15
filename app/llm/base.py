import abc
from typing import AsyncIterator, Any, Dict, List, Optional
from app.llm.schemas import LLMMessage, LLMResponse, ProviderName


class BaseLLMClient(abc.ABC):
    @property
    @abc.abstractmethod
    def provider_name(self) -> ProviderName:
        pass

    @abc.abstractmethod
    async def generate(
        self,
        messages: List[LLMMessage],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        """Generate response from LLM. With ``json_schema`` the provider is asked for JSON
        output (schema-constrained where the provider supports it)."""
        pass

    @abc.abstractmethod
    async def is_healthy(self) -> bool:
        """Check provider connectivity/credentials."""
        pass

    @abc.abstractmethod
    def stream_generate(
        self,
        messages: List[LLMMessage],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> AsyncIterator[str]:
        """Stream text tokens incrementally (implementations are async generators)."""
        ...

