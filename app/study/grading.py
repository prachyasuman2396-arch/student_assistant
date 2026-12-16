"""Quiz grading and flashcard scheduling (pure functions, no I/O)."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional

RATINGS = ("again", "hard", "good", "easy")
# Multiplier on the previous stability (days until the card should be seen again).
_GROWTH = {"hard": 1.2, "good": 2.5, "easy": 4.0}
_FIRST_INTERVAL_DAYS = {"again": 0.0, "hard": 1.0, "good": 2.0, "easy": 4.0}
_AGAIN_DELAY = timedelta(minutes=10)
MAX_STABILITY_DAYS = 365.0


@dataclass
class GradedAnswer:
    question_id: str
    selected_option: str
    correct_option: str
    is_correct: bool


def normalize_option(option: str) -> str:
    return " ".join(str(option).split()).casefold()


def grade(correct_by_question: Dict[str, str], answers: Dict[str, str]) -> List[GradedAnswer]:
    """Grade every question of the quiz. Unanswered questions count as wrong."""
    graded = []
    for qid, correct in correct_by_question.items():
        selected = answers.get(qid, "")
        graded.append(GradedAnswer(qid, selected, correct,
                                   bool(selected) and normalize_option(selected) == normalize_option(correct)))
    return graded


def schedule_review(rating: str, now: datetime, previous_stability: Optional[float] = None) -> tuple[float, datetime]:
    """(new stability in days, due_at). A simple spaced-repetition rule (SM-2-like growth):
    'again' resets to a 10-minute relearning step; otherwise the interval grows."""
    if rating not in RATINGS:
        raise ValueError(f"rating must be one of {RATINGS}")
    if rating == "again":
        return 0.0, now + _AGAIN_DELAY
    if previous_stability is None or previous_stability <= 0:
        stability = _FIRST_INTERVAL_DAYS[rating]
    else:
        stability = min(MAX_STABILITY_DAYS, previous_stability * _GROWTH[rating])
    return stability, now + timedelta(days=stability)
