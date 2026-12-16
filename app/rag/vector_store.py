from typing import Any, Dict, Optional

from pydantic import BaseModel


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    content: str
    similarity_score: float
    metadata: Dict[str, Any] = {}
    parent_chunk_id: Optional[str] = None
    section_title: Optional[str] = None
