from app.db.models.conversation import Conversation
from app.db.models.message import Message, MessageCitation
from app.db.models.study import Flashcard, FlashcardReview
from app.db.models.user import User


def test_no_full_name_on_conversations_or_messages():
    assert "full_name" not in Conversation.__table__.columns
    assert "full_name" not in Message.__table__.columns
    # Auth users table has password_changed_at and profiles hold independent attributes
    assert "password_changed_at" in User.__table__.columns


def test_flashcard_definition_separated_from_review_log():
    fc_cols = set(Flashcard.__table__.columns.keys())
    rev_cols = set(FlashcardReview.__table__.columns.keys())
    # Flashcard definition has no mutable review fields
    assert {"front", "back", "topic", "difficulty"}.issubset(fc_cols)
    assert "reviewed_at" not in fc_cols
    assert "stability" not in fc_cols
    # Review log tracks FSRS scheduling separately
    assert {"flashcard_id", "user_id", "rating", "stability", "retrievability", "due_at"}.issubset(rev_cols)


def test_message_citations_table_normalized():
    cit_cols = set(MessageCitation.__table__.columns.keys())
    assert {"message_id", "chunk_id", "span_start", "span_end", "citation_label"}.issubset(cit_cols)
