"""Retire the legacy memory tables: final backfill into the normalized schema.

The app stopped reading and writing long_term_memories / episodic_memories (Phase 5). This
copies any rows written since migration 007 into semantic_memories / episodic_events (same
mapping as 007, idempotent by id) and marks the legacy tables deprecated. They are dropped in a
later release (see MIGRATION_NOTES.md). Backfilled memories have no embedding yet; the
'embed_missing' consolidation job embeds them with the configured model.

Revision ID: 011_retire_legacy_memory
Revises: 010_single_embedding_config
"""
from alembic import op

revision = "011_retire_legacy_memory"
down_revision = "010_single_embedding_config"
branch_labels = None
depends_on = None

DEPRECATION = "DEPRECATED (Phase 5): not read or written by the app; backfilled into {target}. Dropped in a later release."


def upgrade() -> None:
    op.execute("""
        INSERT INTO semantic_memories (
            id, user_id, memory_type, content, content_summary,
            confidence, is_active, recall_count, created_at, updated_at
        )
        SELECT
            id, user_id,
            CASE
                WHEN memory_type IN ('preference', 'goal', 'knowledge_state', 'learning_style', 'profile_fact') THEN memory_type
                WHEN memory_type IN ('study_goal', 'revision_topic') THEN 'goal'
                WHEN memory_type = 'saved_topic' THEN 'profile_fact'
                ELSE 'preference'
            END,
            content, LEFT(content, 280),
            LEAST(1.0, GREATEST(0.5, importance::DOUBLE PRECISION / 3.0)),
            true, 0, created_at, updated_at
        FROM long_term_memories
        ON CONFLICT (id) DO NOTHING;
    """)
    op.execute("""
        INSERT INTO episodic_events (id, user_id, event_type, payload, occurred_at, conversation_id)
        SELECT
            id, user_id,
            CASE
                WHEN event_type IN ('study_session', 'quiz_completed', 'flashcard_review', 'struggle_detected',
                                    'topic_explored', 'pdf_uploaded', 'concept_mastered') THEN event_type
                WHEN event_type = 'web_research_performed' THEN 'web_research'
                ELSE 'study_session'
            END,
            json_build_object('topic', topic, 'summary', summary, 'details', COALESCE(details_json, '{}'::json))::json,
            created_at, session_id
        FROM episodic_memories
        ON CONFLICT (id) DO NOTHING;
    """)
    op.execute(f"COMMENT ON TABLE long_term_memories IS '{DEPRECATION.format(target='semantic_memories')}'")
    op.execute(f"COMMENT ON TABLE episodic_memories IS '{DEPRECATION.format(target='episodic_events')}'")


def downgrade() -> None:
    # The backfill is additive and harmless to keep; only the deprecation markers are removed.
    op.execute("COMMENT ON TABLE long_term_memories IS NULL")
    op.execute("COMMENT ON TABLE episodic_memories IS NULL")
