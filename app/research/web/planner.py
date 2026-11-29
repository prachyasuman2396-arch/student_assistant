import json
import re
from typing import List, Optional
from app.llm.router import LLMRouter
from app.llm.schemas import ComplexityLevel, LLMMessage, TaskType


class WebQueryPlanner:
    """Decomposes a student's query into 2-4 focused web sub-queries (each <= 120 chars)."""

    def __init__(self, router: Optional[LLMRouter] = None):
        self.router = router or LLMRouter()

    async def decompose(self, query: str) -> List[str]:
        clean = query.strip()
        if not clean:
            return []

        prompt = (
            "Decompose this dental/medical query into 2 to 4 focused web search sub-queries "
            "(each <= 120 characters) targeting official guidelines (ADA, FDA, NIH, WHO) or drug labels.\n"
            f"Query: {clean}\n"
            "Return strictly a JSON array of strings."
        )
        try:
            resp = await self.router.execute_with_fallback(
                task_type=TaskType.CLASSIFICATION,
                messages=[
                    LLMMessage(role="system", content="Output strictly a JSON list of 2-4 short search queries."),
                    LLMMessage(role="user", content=prompt),
                ],
                complexity=ComplexityLevel.LOW,
                temperature=0.1,
                max_tokens=200,
            )
            raw = re.sub(r"^```json\s*|\s*```$", "", resp.content.strip())
            items = json.loads(raw)
            if isinstance(items, list):
                cleaned = [str(s).strip()[:120] for s in items if str(s).strip()]
                if 2 <= len(cleaned) <= 4:
                    return cleaned
        except Exception:
            pass

        # Deterministic 2-subquery fallback
        base = clean[:100]
        return [
            f"{base} ADA guideline"[:120],
            f"{base} FDA clinical recommendation"[:120],
        ]
