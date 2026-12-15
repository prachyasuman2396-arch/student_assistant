from fastapi import APIRouter, Depends

from app.core.rate_limit import RateLimit
from app.api.v1.auth import router as auth_router
from app.api.v1.conversations import router as conversations_router
from app.api.v1.chat import router as chat_router
from app.api.v1.documents import router as documents_router
from app.api.v1.study import router as study_router
from app.api.v1.health import router as health_router
from app.api.v1.profile import router as profile_router
from app.api.v1.memories import router as memories_router
from app.api.v1.memory import router as normalized_memory_router
from app.api.v1.web_research import router as web_research_router
from app.api.v1.mcp import router as mcp_router

api_v1_router = APIRouter(prefix="/api/v1")

api_v1_router.include_router(auth_router)
api_v1_router.include_router(conversations_router)
api_v1_router.include_router(chat_router)
api_v1_router.include_router(documents_router)
api_v1_router.include_router(study_router, dependencies=[Depends(RateLimit("study", per_user="RATE_LIMIT_STUDY_PER_MINUTE_USER", per_ip="RATE_LIMIT_CHAT_PER_MINUTE_IP"))])
api_v1_router.include_router(profile_router)
api_v1_router.include_router(memories_router)
api_v1_router.include_router(normalized_memory_router)
api_v1_router.include_router(web_research_router, dependencies=[Depends(RateLimit("web_research", per_user="RATE_LIMIT_WEB_RESEARCH_PER_MINUTE_USER", per_ip="RATE_LIMIT_CHAT_PER_MINUTE_IP"))])
api_v1_router.include_router(mcp_router, dependencies=[Depends(RateLimit("mcp", per_user="RATE_LIMIT_MCP_PER_MINUTE_USER", per_ip="RATE_LIMIT_CHAT_PER_MINUTE_IP"))])

__all__ = ["api_v1_router", "health_router"]

