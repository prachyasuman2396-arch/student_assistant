"""Practice the student actually does: answering quizzes and reviewing flashcards (Phase 5.3).

Generated items are saved as a QuizSet/QuizQuestions or Flashcards so they can be answered.
Answering writes QuizAttempt/QuizResponse (or FlashcardReview) and, for quizzes, a
"quiz_completed" episodic event through the single memory write path. Generating questions
never counts as completing a quiz.
"""
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.study import Flashcard, FlashcardReview, QuizAttempt, QuizQuestion, QuizResponse, QuizSet
from app.study.grading import grade, schedule_review


class PracticeError(Exception):
    def __init__(self, status: int, detail: str):
        self.status = status
        self.detail = detail
        super().__init__(detail)


async def save_quiz_set(session: AsyncSession, user_id: str, topic: str, difficulty: str,
                        questions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Persist generated MCQs; returns {"quiz_set_id", "question_ids"} (same order)."""
    qs = QuizSet(id=str(uuid.uuid4()), user_id=user_id, topic=topic[:255], difficulty=difficulty,
                 num_questions=len(questions))
    session.add(qs)
    await session.flush()  # no ORM relationship orders these inserts: the set must exist first
    ids = []
    for q in questions:
        qq = QuizQuestion(id=str(uuid.uuid4()), quiz_set_id=qs.id, question_text=q.get("question", ""),
                          options=list(q.get("options") or []), correct_option=str(q.get("correct_answer", ""))[:255],
                          rationale=q.get("explanation") or None)
        session.add(qq)
        ids.append(qq.id)
    await session.commit()
    return {"quiz_set_id": qs.id, "question_ids": ids}


async def save_flashcards(session: AsyncSession, user_id: str, topic: str, cards: List[Dict[str, Any]],
                          conversation_id: Optional[str] = None) -> List[str]:
    ids = []
    for c in cards:
        fc = Flashcard(id=str(uuid.uuid4()), user_id=user_id, front=c.get("question", ""), back=c.get("answer", ""),
                       topic=(c.get("topic") or topic)[:255], difficulty=c.get("difficulty", "medium"))
        session.add(fc)
        ids.append(fc.id)
    await session.commit()
    return ids


async def start_attempt(session: AsyncSession, user_id: str, quiz_set_id: str) -> Dict[str, Any]:
    qs = (await session.execute(
        select(QuizSet).where(and_(QuizSet.id == quiz_set_id, QuizSet.user_id == user_id)))).scalar_one_or_none()
    if qs is None:
        raise PracticeError(404, "Quiz not found or access denied.")
    questions = list((await session.execute(
        select(QuizQuestion).where(QuizQuestion.quiz_set_id == qs.id).order_by(QuizQuestion.id))).scalars().all())
    attempt = QuizAttempt(id=str(uuid.uuid4()), user_id=user_id, quiz_set_id=qs.id)
    session.add(attempt)
    await session.commit()
    return {
        "attempt_id": attempt.id,
        "quiz_set_id": qs.id,
        "topic": qs.topic,
        # No answers: the student is about to take the quiz.
        "questions": [{"id": q.id, "question": q.question_text, "options": q.options} for q in questions],
    }


async def submit_attempt(session: AsyncSession, user_id: str, attempt_id: str, answers: Dict[str, str],
                         time_spent_ms: Optional[Dict[str, int]] = None, embedder: Any = None) -> Dict[str, Any]:
    from app.memory.update import NormalizedMemoryUpdater

    attempt = (await session.execute(
        select(QuizAttempt).where(and_(QuizAttempt.id == attempt_id, QuizAttempt.user_id == user_id))
    )).scalar_one_or_none()
    if attempt is None:
        raise PracticeError(404, "Attempt not found or access denied.")
    if attempt.completed_at is not None:
        raise PracticeError(409, "This attempt was already submitted.")
    qs = await session.get(QuizSet, attempt.quiz_set_id)
    questions = list((await session.execute(
        select(QuizQuestion).where(QuizQuestion.quiz_set_id == attempt.quiz_set_id))).scalars().all())
    by_id = {q.id: q for q in questions}
    unknown = set(answers) - set(by_id)
    if unknown:
        raise PracticeError(422, f"Answers for questions not in this quiz: {sorted(unknown)}")

    graded = grade({q.id: q.correct_option for q in questions}, answers)
    for g in graded:
        session.add(QuizResponse(id=str(uuid.uuid4()), attempt_id=attempt.id, question_id=g.question_id,
                                 selected_option=g.selected_option[:255], is_correct=g.is_correct,
                                 time_spent_ms=int((time_spent_ms or {}).get(g.question_id, 0))))
    correct = sum(g.is_correct for g in graded)
    attempt.score = round(correct / len(graded), 4) if graded else 0.0
    attempt.completed_at = datetime.now(timezone.utc)
    topic = qs.topic if qs else "quiz"
    missed = [by_id[g.question_id].question_text[:160] for g in graded if not g.is_correct][:3]
    summary = f"Completed a quiz on {topic}: {correct}/{len(graded)} correct."
    await NormalizedMemoryUpdater(session, embedder=embedder).record_event(
        user_id, "quiz_completed",
        {"summary": summary, "topic": topic, "score": attempt.score, "correct": correct, "total": len(graded),
         "missed_questions": missed},
        embed_text=f"{summary} Missed: {' | '.join(missed)}", quiz_attempt_id=attempt.id, commit=False,
    )
    await session.commit()
    return {
        "attempt_id": attempt.id,
        "score": attempt.score,
        "correct": correct,
        "total": len(graded),
        "results": [{"question_id": g.question_id, "selected_option": g.selected_option,
                     "correct_option": g.correct_option, "is_correct": g.is_correct,
                     "rationale": by_id[g.question_id].rationale} for g in graded],
    }


async def review_flashcard(session: AsyncSession, user_id: str, flashcard_id: str, rating: str,
                           now: Optional[datetime] = None) -> Dict[str, Any]:
    card = (await session.execute(
        select(Flashcard).where(and_(Flashcard.id == flashcard_id, Flashcard.user_id == user_id)))).scalar_one_or_none()
    if card is None:
        raise PracticeError(404, "Flashcard not found or access denied.")
    last = (await session.execute(
        select(FlashcardReview).where(FlashcardReview.flashcard_id == card.id)
        .order_by(FlashcardReview.reviewed_at.desc()).limit(1))).scalar_one_or_none()
    ref = now or datetime.now(timezone.utc)
    try:
        stability, due_at = schedule_review(rating, ref, last.stability if last else None)
    except ValueError as e:
        raise PracticeError(422, str(e))
    review = FlashcardReview(id=str(uuid.uuid4()), flashcard_id=card.id, user_id=user_id, reviewed_at=ref,
                             rating=rating, stability=stability, retrievability=1.0, due_at=due_at)
    session.add(review)
    await session.commit()
    return {"review_id": review.id, "rating": rating, "stability_days": stability, "due_at": due_at.isoformat()}
