"""Student-facing memory controls (normalized schema).

/memories               semantic memories: list, "remember this", edit, delete
/memories/{tier}        episodic events, procedural memories, archived memories: list, delete
DELETE /memories        delete every memory tier and archive ("delete my data")
"""
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_user
from app.db.models.user import User
from app.db.session import get_db
from app.memory import admin
from app.memory.validation import InvalidMemoryError
from app.rag.models import get_embedder

router = APIRouter(prefix="/memories", tags=["Memory"])

SemanticType = Literal["goal", "preference", "learning_style", "profile_fact", "knowledge_state"]
# Names the old /memories API accepted, mapped onto the normalized types.
LEGACY_TYPES = {"study_goal": "goal", "revision_topic": "goal", "saved_topic": "profile_fact"}
DELETE_ALL_CONFIRMATION = "delete-all-my-memories"


class MemoryItemResponse(BaseModel):
    id: str
    user_id: str
    memory_type: str
    content: str
    topic: Optional[str] = None  # short summary (kept for the existing UI)
    importance: int  # 1-3, from confidence (kept for the existing UI)
    metadata_json: Dict[str, Any] = {}
    created_at: str
    updated_at: str


class CreateMemoryRequest(BaseModel):
    content: str = Field(min_length=1, max_length=2000)
    memory_type: str = "preference"


class UpdateMemoryRequest(BaseModel):
    content: Optional[str] = Field(default=None, min_length=1, max_length=2000)
    memory_type: Optional[SemanticType] = None


def _semantic_type(value: str) -> str:
    value = LEGACY_TYPES.get(value, value)
    if value not in ("goal", "preference", "learning_style", "profile_fact", "knowledge_state"):
        raise HTTPException(status_code=422, detail=f"Unknown memory type {value!r}.")
    return value


def _semantic_item(m: Any) -> MemoryItemResponse:
    return MemoryItemResponse(
        id=m.id, user_id=m.user_id, memory_type=m.memory_type, content=m.content, topic=m.content_summary,
        importance=1 if m.confidence < 0.5 else 2 if m.confidence < 0.8 else 3,
        metadata_json={"confidence": m.confidence, "recall_count": m.recall_count, "is_active": m.is_active},
        created_at=m.created_at.isoformat(), updated_at=m.updated_at.isoformat(),
    )


def _row(m: Any) -> Dict[str, Any]:
    out = {c.name: getattr(m, c.name) for c in m.__table__.columns}
    return {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in out.items()}


@router.get("", response_model=List[MemoryItemResponse])
async def list_memories(
    memory_type: Optional[str] = Query(None),
    include_inactive: bool = Query(False, description="Include memories consolidation has deactivated"),
    limit: int = Query(50, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    items = await admin.list_tier(session, current_user.id, "semantic", limit=limit, include_inactive=include_inactive)
    if memory_type:
        wanted = _semantic_type(memory_type)
        items = [m for m in items if m.memory_type == wanted]
    return [_semantic_item(m) for m in items]


@router.post("", response_model=MemoryItemResponse, status_code=status.HTTP_201_CREATED)
async def remember(
    req: CreateMemoryRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    """Explicit "remember this" (UI action): stored with high confidence."""
    from app.memory.update import NormalizedMemoryUpdater

    try:
        mem_id = await NormalizedMemoryUpdater(session, embedder=get_embedder()).add_semantic_memory(
            user_id=current_user.id, content=req.content, memory_type=_semantic_type(req.memory_type)
        )
    except InvalidMemoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    items = await admin.list_tier(session, current_user.id, "semantic", limit=100, include_inactive=True)
    return _semantic_item(next(m for m in items if m.id == mem_id))


@router.patch("/{memory_id}", response_model=MemoryItemResponse)
async def edit_memory(
    memory_id: str,
    req: UpdateMemoryRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    try:
        mem = await admin.update_semantic(session, current_user.id, memory_id, get_embedder(),
                                          content=req.content, memory_type=req.memory_type)
    except InvalidMemoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    if mem is None:
        raise HTTPException(status_code=404, detail="Memory not found or access denied.")
    return _semantic_item(mem)


@router.delete("", status_code=status.HTTP_200_OK)
async def delete_all_memories(
    confirm: str = Query(..., description=f"Must be '{DELETE_ALL_CONFIRMATION}'"),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    """Delete my data: every memory tier, the archives and derived web evidence."""
    if confirm != DELETE_ALL_CONFIRMATION:
        raise HTTPException(status_code=400, detail=f"Pass confirm={DELETE_ALL_CONFIRMATION} to delete all memories.")
    return {"status": "deleted", "deleted": await admin.delete_all_user_memory(session, current_user.id)}


@router.get("/{tier}")
async def list_other_tier(
    tier: Literal["episodic", "procedural", "archived_semantic", "archived_procedural"],
    limit: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    items = await admin.list_tier(session, current_user.id, tier, limit=limit, include_inactive=True)
    return [_row(m) for m in items]


@router.delete("/{tier}/{item_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_other_tier_item(
    tier: Literal["semantic", "episodic", "procedural", "archived_semantic", "archived_procedural"],
    item_id: str,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    if not await admin.delete_one(session, current_user.id, tier, item_id):
        raise HTTPException(status_code=404, detail="Memory not found or access denied.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/{memory_id}")
async def delete_memory(
    memory_id: str,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    """Delete a semantic memory (permanently)."""
    if not await admin.delete_one(session, current_user.id, "semantic", memory_id):
        raise HTTPException(status_code=404, detail="Memory not found or access denied.")
    return {"status": "success", "deleted_id": memory_id, "deleted": True}
