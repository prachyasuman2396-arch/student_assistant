from typing import List, Optional, Dict, Any
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from app.db.session import get_db
from app.db.repositories.study_repo import StudyRepository
from app.study.service import (
    StudyService,
    QuizQuestionItem,
    FlashcardItem,
    VivaQuestionItem,
)
from app.api.dependencies import get_current_user
from app.db.models.user import User

router = APIRouter(prefix="/study", tags=["Study Tools & Exam Prep"])


class QuizGenerateRequest(BaseModel):
    topic: str
    num_questions: int = 3
    difficulty: str = "medium"


class FlashcardGenerateRequest(BaseModel):
    topic: str
    count: int = 5
    difficulty: str = "medium"


class VivaGenerateRequest(BaseModel):
    topic: str
    count: int = 3
    difficulty: str = "medium"


class StudyPlanRequest(BaseModel):
    subject: str
    duration_weeks: int = 4
    hours_per_week: int = 10


class RevisionSummaryRequest(BaseModel):
    topic: str


class DerivationRequest(BaseModel):
    concept: str


class TopicComparisonRequest(BaseModel):
    topic_a: str
    topic_b: str


class StudyCardResponse(BaseModel):
    id: str
    card_type: str
    topic: str
    question: str
    answer: str
    explanation: Optional[str] = None
    options: Optional[list] = None
    difficulty: str
    created_at: datetime


@router.post("/quiz", response_model=List[QuizQuestionItem])
async def generate_quiz(
    req: QuizGenerateRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    service = StudyService(session)
    return await service.generate_quiz(
        user_id=current_user.id,
        topic=req.topic,
        num_questions=req.num_questions,
        difficulty=req.difficulty,
    )


@router.post("/flashcards", response_model=List[FlashcardItem])
async def generate_flashcards(
    req: FlashcardGenerateRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    service = StudyService(session)
    return await service.generate_flashcards(
        user_id=current_user.id,
        topic=req.topic,
        count=req.count,
        difficulty=req.difficulty,
    )


@router.post("/viva", response_model=List[VivaQuestionItem])
async def generate_viva(
    req: VivaGenerateRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    service = StudyService(session)
    return await service.generate_viva_questions(
        user_id=current_user.id,
        topic=req.topic,
        count=req.count,
        difficulty=req.difficulty,
    )


@router.post("/plan", response_model=Dict[str, Any])
async def generate_study_plan(
    req: StudyPlanRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    service = StudyService(session)
    return await service.generate_study_plan(
        user_id=current_user.id,
        subject=req.subject,
        duration_weeks=req.duration_weeks,
        hours_per_week=req.hours_per_week,
    )


@router.post("/summary", response_model=Dict[str, str])
async def generate_revision_summary(
    req: RevisionSummaryRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    service = StudyService(session)
    return await service.generate_revision_summary(
        user_id=current_user.id,
        topic=req.topic,
    )


@router.post("/derivation", response_model=Dict[str, str])
async def generate_derivation(
    req: DerivationRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    service = StudyService(session)
    return await service.generate_derivation(
        user_id=current_user.id,
        concept=req.concept,
    )


@router.post("/compare", response_model=Dict[str, str])
async def generate_topic_comparison(
    req: TopicComparisonRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    service = StudyService(session)
    return await service.generate_topic_comparison(
        user_id=current_user.id,
        topic_a=req.topic_a,
        topic_b=req.topic_b,
    )


@router.get("/cards", response_model=List[StudyCardResponse])
async def list_study_cards(
    card_type: Optional[str] = None,
    topic: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    repo = StudyRepository(session)
    cards = await repo.list_by_user(
        user_id=current_user.id,
        card_type=card_type,
        topic=topic,
        limit=limit,
        offset=offset,
    )
    return [
        StudyCardResponse(
            id=c.id,
            card_type=c.card_type,
            topic=c.topic,
            question=c.question,
            answer=c.answer,
            explanation=c.explanation,
            options=c.options,
            difficulty=c.difficulty,
            created_at=c.created_at,
        )
        for c in cards
    ]


# --------------------------------------------------------------------------------------------
# Practice: answering quizzes and reviewing flashcards (writes attempts, responses, reviews and
# the "quiz_completed" memory event). Generating questions alone never counts as completion.
# --------------------------------------------------------------------------------------------
class QuizAnswer(BaseModel):
    question_id: str
    selected_option: str
    time_spent_ms: int = 0


class SubmitAttemptRequest(BaseModel):
    answers: List[QuizAnswer]


class FlashcardReviewRequest(BaseModel):
    rating: str  # again | hard | good | easy


async def _practice(call):
    from app.study.practice import PracticeError

    try:
        return await call
    except PracticeError as e:
        raise HTTPException(status_code=e.status, detail=e.detail)


@router.post("/quizzes/{quiz_set_id}/attempts")
async def start_quiz_attempt(
    quiz_set_id: str,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    """Start answering a generated quiz. Returns the questions without the answers."""
    from app.study.practice import start_attempt

    return await _practice(start_attempt(session, current_user.id, quiz_set_id))


@router.post("/attempts/{attempt_id}/submit")
async def submit_quiz_attempt(
    attempt_id: str,
    req: SubmitAttemptRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    """Grade the answers once; records the attempt and a "quiz_completed" learning event."""
    from app.rag.models import get_embedder
    from app.study.practice import submit_attempt

    answers = {a.question_id: a.selected_option for a in req.answers}
    times = {a.question_id: a.time_spent_ms for a in req.answers}
    return await _practice(submit_attempt(session, current_user.id, attempt_id, answers, times, embedder=get_embedder()))


@router.post("/flashcards/{flashcard_id}/reviews")
async def review_flashcard(
    flashcard_id: str,
    req: FlashcardReviewRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    """Record a flashcard review (again/hard/good/easy) and schedule the next one."""
    from app.study.practice import review_flashcard as review

    return await _practice(review(session, current_user.id, flashcard_id, req.rating))

