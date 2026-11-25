"""Migration: backfill existing long_term_memories and episodic_memories into normalized tables

Revision ID: 007_backfill_normalized_memories
Revises: 006_normalized_memory_schema
Create Date: 2026-11-26 01:20:00.000000

"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = '007_backfill_normalized_memories'
down_revision = '006_normalized_memory_schema'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Seed default academic_levels lookup rows idempotently
    op.execute("""
        INSERT INTO academic_levels (id, code, label) VALUES
          ('lvl-bds', 'BDS', 'Bachelor of Dental Surgery'),
          ('lvl-dmd', 'DMD', 'Doctor of Medicine in Dentistry'),
          ('lvl-dds', 'DDS', 'Doctor of Dental Surgery'),
          ('lvl-pg',  'BDS_POSTGRAD', 'Dental Postgraduate / Resident')
        ON CONFLICT (code) DO NOTHING;
    """)

    # Backfill long_term_memories -> semantic_memories (idempotent via id)
    op.execute("""
        INSERT INTO semantic_memories (
            id, user_id, memory_type, content, content_summary,
            confidence, is_active, recall_count, created_at, updated_at
        )
        SELECT
            id,
            user_id,
            CASE
                WHEN memory_type IN ('preference', 'goal', 'knowledge_state', 'learning_style', 'profile_fact') THEN memory_type
                WHEN memory_type = 'study_goal' THEN 'goal'
                ELSE 'preference'
            END,
            content,
            LEFT(content, 280),
            LEAST(1.0, GREATEST(0.5, importance::DOUBLE PRECISION / 3.0)),
            true,
            0,
            created_at,
            updated_at
        FROM long_term_memories
        ON CONFLICT (id) DO NOTHING;
    """)

    # Backfill episodic_memories -> episodic_events (idempotent via id)
    op.execute("""
        INSERT INTO episodic_events (
            id, user_id, event_type, payload, occurred_at, conversation_id
        )
        SELECT
            id,
            user_id,
            CASE
                WHEN event_type IN ('study_session', 'quiz_completed', 'flashcard_review', 'struggle_detected', 'topic_explored', 'pdf_uploaded', 'concept_mastered') THEN event_type
                ELSE 'study_session'
            END,
            json_build_object('topic', topic, 'summary', summary, 'details', COALESCE(details_json, '{}'::json))::jsonb,
            created_at,
            session_id
        FROM episodic_memories
        ON CONFLICT (id) DO NOTHING;
    """)


def downgrade() -> None:
    # Backfill is non-destructive; no-op on downgrade
    pass
