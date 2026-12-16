"""Quiz grading and flashcard scheduling rules."""
from datetime import datetime, timedelta, timezone

import pytest

from app.study.grading import grade, schedule_review

NOW = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)


def test_grading_is_case_and_space_insensitive_and_counts_unanswered_as_wrong():
    graded = grade({"q1": "Lidocaine", "q2": "B) Articaine", "q3": "EDTA"},
                   {"q1": "  lidocaine ", "q2": "b)  articaine", "q9": "ignored"})
    assert [g.is_correct for g in graded] == [True, True, False]
    assert graded[2].selected_option == ""


def test_first_reviews_then_growth_then_relearning():
    s, due = schedule_review("good", NOW)
    assert (s, due) == (2.0, NOW + timedelta(days=2))
    s2, due2 = schedule_review("good", NOW, previous_stability=s)
    assert s2 == 5.0 and due2 == NOW + timedelta(days=5)
    s3, due3 = schedule_review("again", NOW, previous_stability=s2)
    assert s3 == 0.0 and due3 == NOW + timedelta(minutes=10)
    assert schedule_review("easy", NOW, previous_stability=200)[0] == 365.0


def test_unknown_rating_is_rejected():
    with pytest.raises(ValueError):
        schedule_review("perfect", NOW)
