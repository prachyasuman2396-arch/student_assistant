import json
from unittest.mock import AsyncMock, MagicMock
import pytest

from app.llm.schemas import LLMResponse, ProviderName
from app.research.web.compressor import WebCompressor
from app.research.web.schemas import ValidatedPage


def _make_validated_page(text: str = "ADA recommends 5000 ppm fluoride toothpaste for high caries risk adults.") -> ValidatedPage:
    return ValidatedPage(
        url="https://www.ada.org/guidelines/caries",
        final_url="https://www.ada.org/guidelines/caries",
        domain="www.ada.org",
        publisher="ADA",
        title="ADA Caries Guideline",
        main_content=text,
        content_type="guideline",
        source_credibility=8.0,
        relevance_score=0.9,
    )


@pytest.mark.asyncio
async def test_compressor_valid_page_returns_bounded_cards():
    mock_router = MagicMock()
    mock_router.execute_with_fallback = AsyncMock(
        return_value=LLMResponse(
            content=json.dumps({
                "cards": [
                    {
                        "claim": "ADA recommends 5000 ppm fluoride toothpaste for high caries risk adults.",
                        "supporting_quote": "ADA recommends 5000 ppm fluoride toothpaste",
                        "confidence": 0.92,
                        "content_type": "guideline",
                    }
                ]
            }),
            provider=ProviderName.GROQ,
            model="llama-3.1-8b-instant",
            tokens_used=150,
        )
    )
    comp = WebCompressor(router=mock_router)
    cards = await comp.compress(_make_validated_page(), query="ADA fluoride guideline")

    assert len(cards) == 1
    assert cards[0].content_type == "guideline"
    assert len(cards[0].claim) <= 280
    assert len(cards[0].supporting_quote) <= 200


@pytest.mark.asyncio
async def test_compressor_retries_on_malformed_json_then_succeeds():
    mock_router = MagicMock()
    mock_router.execute_with_fallback = AsyncMock(
        side_effect=[
            LLMResponse(content="not valid json", provider=ProviderName.GROQ, model="llama-3.1-8b-instant"),
            LLMResponse(
                content=json.dumps({
                    "cards": [{
                        "claim": "Fluoride varnish reduces coronal caries.",
                        "supporting_quote": "Fluoride varnish reduces coronal caries.",
                        "confidence": 0.85,
                        "content_type": "guideline",
                    }]
                }),
                provider=ProviderName.GROQ,
                model="llama-3.1-8b-instant",
            ),
        ]
    )
    comp = WebCompressor(router=mock_router)
    page = _make_validated_page("Guidance summary. Fluoride varnish reduces coronal caries. Apply twice yearly.")
    cards = await comp.compress(page, query="fluoride")
    assert len(cards) == 1
    assert mock_router.execute_with_fallback.call_count == 2


@pytest.mark.asyncio
async def test_compressor_drops_source_after_3_schema_failures():
    mock_router = MagicMock()
    mock_router.execute_with_fallback = AsyncMock(
        return_value=LLMResponse(content="{bad json", provider=ProviderName.GROQ, model="llama-3.1-8b-instant")
    )
    comp = WebCompressor(router=mock_router)
    cards = await comp.compress(_make_validated_page(), query="fluoride")
    assert cards == []
    assert mock_router.execute_with_fallback.call_count == 3


def test_compressor_enforces_6k_token_input_cap():
    huge = "word " * 20000
    truncated = WebCompressor._truncate_to_tokens(huge, max_tokens=6000)
    assert len(truncated) <= 24000
