"""Migration: normalized identity, documents, citations, study artifacts, and 4-tier memory schema

Revision ID: 006_normalized_memory_schema
Revises: 005_multi_extractor_hybrid_rag
Create Date: 2026-11-26 01:15:00.000000

"""
from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from app.core.config import settings

# revision identifiers, used by Alembic.
revision = '006_normalized_memory_schema'
down_revision = '005_multi_extractor_hybrid_rag'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # 1. Identity & Auth normalization
    op.create_table(
        'academic_levels',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('code', sa.String(length=50), nullable=False),
        sa.Column('label', sa.String(length=120), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('code'),
    )
    op.create_table(
        'institutions',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('name', sa.String(length=255), nullable=False),
        sa.Column('country', sa.String(length=100), nullable=True),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('name'),
    )
    op.add_column('users', sa.Column('password_changed_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('user_profiles', sa.Column('full_name', sa.String(length=255), nullable=True))
    op.add_column('user_profiles', sa.Column('academic_level_id', sa.String(length=36), nullable=True))
    op.add_column('user_profiles', sa.Column('institution_id', sa.String(length=36), nullable=True))
    op.add_column('user_profiles', sa.Column('timezone', sa.String(length=64), nullable=False, server_default='UTC'))
    op.add_column('user_profiles', sa.Column('preferred_language', sa.String(length=16), nullable=False, server_default='en'))
    op.create_foreign_key('fk_user_profiles_level', 'user_profiles', 'academic_levels', ['academic_level_id'], ['id'], ondelete='SET NULL')
    op.create_foreign_key('fk_user_profiles_inst', 'user_profiles', 'institutions', ['institution_id'], ['id'], ondelete='SET NULL')

    # 2. Documents & Tags
    op.create_table(
        'document_pages',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('doc_id', sa.String(length=36), nullable=False),
        sa.Column('page_number', sa.Integer(), nullable=False),
        sa.Column('word_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('triage_result', sa.JSON(), nullable=True),
        sa.ForeignKeyConstraint(['doc_id'], ['documents.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_document_pages_doc_id', 'document_pages', ['doc_id'])

    op.create_table(
        'document_tags',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=False),
        sa.Column('name', sa.String(length=100), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_document_tags_user_id', 'document_tags', ['user_id'])

    op.create_table(
        'document_tag_map',
        sa.Column('doc_id', sa.String(length=36), nullable=False),
        sa.Column('tag_id', sa.String(length=36), nullable=False),
        sa.ForeignKeyConstraint(['doc_id'], ['documents.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['tag_id'], ['document_tags.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('doc_id', 'tag_id'),
    )

    # 3. Conversations & Message Citations
    op.add_column('conversations', sa.Column('last_message_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('conversations', sa.Column('archived_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('messages', sa.Column('user_id', sa.String(length=36), nullable=True))
    op.add_column('messages', sa.Column('parent_message_id', sa.String(length=36), nullable=True))
    op.create_foreign_key('fk_messages_user_id', 'messages', 'users', ['user_id'], ['id'], ondelete='CASCADE')
    op.create_foreign_key('fk_messages_parent', 'messages', 'messages', ['parent_message_id'], ['id'], ondelete='SET NULL')
    op.create_index('ix_messages_user_id', 'messages', ['user_id'])

    op.create_table(
        'message_citations',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('message_id', sa.String(length=36), nullable=False),
        sa.Column('chunk_id', sa.String(length=36), nullable=False),
        sa.Column('span_start', sa.Integer(), nullable=True),
        sa.Column('span_end', sa.Integer(), nullable=True),
        sa.Column('citation_label', sa.String(length=255), nullable=False),
        sa.ForeignKeyConstraint(['message_id'], ['messages.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['chunk_id'], ['document_chunks.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_message_citations_message_id', 'message_citations', ['message_id'])
    op.create_index('ix_message_citations_chunk_id', 'message_citations', ['chunk_id'])

    # 4. Normalized Study Artifacts
    op.create_table(
        'flashcards',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=False),
        sa.Column('doc_id', sa.String(length=36), nullable=True),
        sa.Column('front', sa.Text(), nullable=False),
        sa.Column('back', sa.Text(), nullable=False),
        sa.Column('topic', sa.String(length=255), nullable=False),
        sa.Column('difficulty', sa.String(length=32), nullable=False, server_default='medium'),
        sa.Column('source_conversation_id', sa.String(length=36), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['doc_id'], ['documents.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['source_conversation_id'], ['conversations.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_flashcards_user_id', 'flashcards', ['user_id'])
    op.create_index('ix_flashcards_topic', 'flashcards', ['topic'])

    op.create_table(
        'flashcard_reviews',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('flashcard_id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=False),
        sa.Column('reviewed_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('rating', sa.String(length=16), nullable=False),
        sa.Column('stability', sa.Float(), nullable=False, server_default='1.0'),
        sa.Column('retrievability', sa.Float(), nullable=False, server_default='1.0'),
        sa.Column('due_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['flashcard_id'], ['flashcards.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_flashcard_reviews_flashcard_id', 'flashcard_reviews', ['flashcard_id'])
    op.create_index('ix_flashcard_reviews_user_id', 'flashcard_reviews', ['user_id'])

    op.create_table(
        'quiz_sets',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=False),
        sa.Column('topic', sa.String(length=255), nullable=False),
        sa.Column('difficulty', sa.String(length=32), nullable=False, server_default='medium'),
        sa.Column('num_questions', sa.Integer(), nullable=False, server_default='5'),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_quiz_sets_user_id', 'quiz_sets', ['user_id'])

    op.create_table(
        'quiz_questions',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('quiz_set_id', sa.String(length=36), nullable=False),
        sa.Column('question_text', sa.Text(), nullable=False),
        sa.Column('options', sa.JSON(), nullable=False),
        sa.Column('correct_option', sa.String(length=255), nullable=False),
        sa.Column('rationale', sa.Text(), nullable=True),
        sa.Column('distractor_rationales', sa.JSON(), nullable=True),
        sa.ForeignKeyConstraint(['quiz_set_id'], ['quiz_sets.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_quiz_questions_quiz_set_id', 'quiz_questions', ['quiz_set_id'])

    op.create_table(
        'quiz_attempts',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=False),
        sa.Column('quiz_set_id', sa.String(length=36), nullable=False),
        sa.Column('started_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('completed_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('score', sa.Float(), nullable=True),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['quiz_set_id'], ['quiz_sets.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_quiz_attempts_user_id', 'quiz_attempts', ['user_id'])

    op.create_table(
        'quiz_responses',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('attempt_id', sa.String(length=36), nullable=False),
        sa.Column('question_id', sa.String(length=36), nullable=False),
        sa.Column('selected_option', sa.String(length=255), nullable=False),
        sa.Column('is_correct', sa.Boolean(), nullable=False),
        sa.Column('time_spent_ms', sa.Integer(), nullable=False, server_default='0'),
        sa.ForeignKeyConstraint(['attempt_id'], ['quiz_attempts.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['question_id'], ['quiz_questions.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_quiz_responses_attempt_id', 'quiz_responses', ['attempt_id'])

    # 5. Semantic Memory Tables
    op.create_table(
        'semantic_memories',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=False),
        sa.Column('memory_type', sa.String(length=32), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('content_summary', sa.String(length=280), nullable=False),
        sa.Column('confidence', sa.Float(), nullable=False, server_default='0.7'),
        sa.Column('is_active', sa.Boolean(), nullable=False, server_default=sa.text('true')),
        sa.Column('last_recalled_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('recall_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('expires_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_semantic_memories_user_id', 'semantic_memories', ['user_id'])
    op.create_index('ix_sem_mem_user_type_active_upd', 'semantic_memories', ['user_id', 'memory_type', 'is_active', 'updated_at'])
    op.create_index('ix_sem_mem_user_summary', 'semantic_memories', ['user_id', 'content_summary'])

    op.create_table(
        'semantic_memory_embeddings',
        sa.Column('memory_id', sa.String(length=36), nullable=False),
        sa.Column('embedding', Vector(settings.EMBED_DIMENSION), nullable=False),
        sa.Column('embedding_model', sa.String(length=64), nullable=False, server_default=settings.EMBED_MODEL),
        sa.Column('embedded_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['memory_id'], ['semantic_memories.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('memory_id'),
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_sem_mem_emb_hnsw "
        "ON semantic_memory_embeddings USING hnsw (embedding vector_cosine_ops);"
    )

    op.create_table(
        'semantic_memory_sources',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('memory_id', sa.String(length=36), nullable=False),
        sa.Column('source_type', sa.String(length=16), nullable=False),
        sa.Column('source_id', sa.String(length=36), nullable=False),
        sa.Column('extracted_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['memory_id'], ['semantic_memories.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_semantic_memory_sources_memory_id', 'semantic_memory_sources', ['memory_id'])

    op.create_table(
        'semantic_memory_relations',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=False),
        sa.Column('subject_id', sa.String(length=36), nullable=False),
        sa.Column('relation', sa.String(length=64), nullable=False),
        sa.Column('object_id', sa.String(length=36), nullable=False),
        sa.Column('weight', sa.Float(), nullable=False, server_default='1.0'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['subject_id'], ['semantic_memories.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['object_id'], ['semantic_memories.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )

    op.create_table(
        'archived_semantic_memories',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=False),
        sa.Column('memory_type', sa.String(length=32), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('content_summary', sa.String(length=280), nullable=False),
        sa.Column('confidence', sa.Float(), nullable=False),
        sa.Column('is_active', sa.Boolean(), nullable=False, server_default=sa.text('false')),
        sa.Column('recall_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('last_recalled_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('expires_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('archived_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_archived_semantic_memories_user_id', 'archived_semantic_memories', ['user_id'])

    # 6. Episodic Events & Embeddings
    op.create_table(
        'episodic_events',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=False),
        sa.Column('event_type', sa.String(length=32), nullable=False),
        sa.Column('payload', sa.JSON(), nullable=False),
        sa.Column('occurred_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('conversation_id', sa.String(length=36), nullable=True),
        sa.Column('quiz_attempt_id', sa.String(length=36), nullable=True),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_episodic_events_user_id', 'episodic_events', ['user_id'])
    op.create_index('ix_ep_events_user_occurred', 'episodic_events', ['user_id', 'occurred_at'])
    op.create_index('ix_ep_events_user_type_occurred', 'episodic_events', ['user_id', 'event_type', 'occurred_at'])

    op.create_table(
        'episodic_event_embeddings',
        sa.Column('event_id', sa.String(length=36), nullable=False),
        sa.Column('embedding', Vector(settings.EMBED_DIMENSION), nullable=False),
        sa.Column('embedded_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['event_id'], ['episodic_events.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('event_id'),
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_ep_event_emb_hnsw "
        "ON episodic_event_embeddings USING hnsw (embedding vector_cosine_ops);"
    )

    # 7. Procedural Memories & Audit Tables
    op.create_table(
        'procedural_memories',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=False),
        sa.Column('procedure_type', sa.String(length=32), nullable=False),
        sa.Column('trigger', sa.Text(), nullable=False),
        sa.Column('trigger_struct', sa.JSON(), nullable=False),
        sa.Column('action', sa.Text(), nullable=False),
        sa.Column('action_struct', sa.JSON(), nullable=False),
        sa.Column('preconditions', sa.JSON(), nullable=False),
        sa.Column('postconditions', sa.JSON(), nullable=False),
        sa.Column('success_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('failure_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('success_rate', sa.Float(), nullable=False, server_default='0.0'),
        sa.Column('learned_from', sa.String(length=32), nullable=False, server_default='consolidation_job'),
        sa.Column('is_active', sa.Boolean(), nullable=False, server_default=sa.text('false')),
        sa.Column('last_used_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_procedural_memories_user_id', 'procedural_memories', ['user_id'])
    op.create_index('ix_proc_mem_user_type_active_used', 'procedural_memories', ['user_id', 'procedure_type', 'is_active', 'last_used_at'])
    op.create_index('ix_proc_mem_user_success', 'procedural_memories', ['user_id', 'success_rate'])

    # Trigger to maintain procedural_memories.success_rate
    op.execute("""
        CREATE OR REPLACE FUNCTION proc_mem_success_rate_trigger() RETURNS trigger AS $$
        DECLARE
            total INT;
        BEGIN
            total := COALESCE(NEW.success_count, 0) + COALESCE(NEW.failure_count, 0);
            IF total > 0 THEN
                NEW.success_rate := NEW.success_count::DOUBLE PRECISION / total::DOUBLE PRECISION;
            ELSE
                NEW.success_rate := 0.0;
            END IF;
            RETURN NEW;
        END
        $$ LANGUAGE plpgsql;
    """)
    op.execute("""
        DROP TRIGGER IF EXISTS trg_proc_mem_success_rate ON procedural_memories;
        CREATE TRIGGER trg_proc_mem_success_rate
        BEFORE INSERT OR UPDATE OF success_count, failure_count ON procedural_memories
        FOR EACH ROW EXECUTE FUNCTION proc_mem_success_rate_trigger();
    """)

    op.create_table(
        'procedural_memory_embeddings',
        sa.Column('memory_id', sa.String(length=36), nullable=False),
        sa.Column('embedding', Vector(settings.EMBED_DIMENSION), nullable=False),
        sa.Column('embedded_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['memory_id'], ['procedural_memories.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('memory_id'),
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_proc_mem_emb_hnsw "
        "ON procedural_memory_embeddings USING hnsw (embedding vector_cosine_ops);"
    )

    op.create_table(
        'procedural_memory_steps',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('memory_id', sa.String(length=36), nullable=False),
        sa.Column('step_number', sa.Integer(), nullable=False),
        sa.Column('instruction', sa.Text(), nullable=False),
        sa.Column('expected_state', sa.JSON(), nullable=True),
        sa.ForeignKeyConstraint(['memory_id'], ['procedural_memories.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_procedural_memory_steps_memory_id', 'procedural_memory_steps', ['memory_id'])

    op.create_table(
        'procedural_memory_invocations',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('memory_id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=False),
        sa.Column('invoked_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('context_snapshot', sa.JSON(), nullable=False),
        sa.Column('outcome', sa.String(length=16), nullable=False, server_default='neutral'),
        sa.Column('outcome_meta', sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(['memory_id'], ['procedural_memories.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_procedural_memory_invocations_memory_id', 'procedural_memory_invocations', ['memory_id'])
    op.create_index('ix_procedural_memory_invocations_user_id', 'procedural_memory_invocations', ['user_id'])

    op.create_table(
        'archived_procedural_memories',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=False),
        sa.Column('procedure_type', sa.String(length=32), nullable=False),
        sa.Column('trigger', sa.Text(), nullable=False),
        sa.Column('action', sa.Text(), nullable=False),
        sa.Column('success_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('failure_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('success_rate', sa.Float(), nullable=False, server_default='0.0'),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('archived_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_archived_procedural_memories_user_id', 'archived_procedural_memories', ['user_id'])

    op.create_table(
        'procedural_templates',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('procedure_type', sa.String(length=32), nullable=False),
        sa.Column('trigger', sa.Text(), nullable=False),
        sa.Column('trigger_struct', sa.JSON(), nullable=False),
        sa.Column('action', sa.Text(), nullable=False),
        sa.Column('action_struct', sa.JSON(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint('id'),
    )

    # 8. Consolidation Jobs audit table
    op.create_table(
        'consolidation_jobs',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=True),
        sa.Column('job_type', sa.String(length=32), nullable=False),
        sa.Column('started_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('completed_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('status', sa.String(length=16), nullable=False, server_default='queued'),
        sa.Column('input_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('output_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('error', sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_consolidation_jobs_user_id', 'consolidation_jobs', ['user_id'])
    op.create_index('ix_consolidation_jobs_type_status', 'consolidation_jobs', ['job_type', 'status', 'started_at'])

    # 9. Materialized view: message_window (last 20 messages per conversation)
    op.execute("""
        CREATE MATERIALIZED VIEW IF NOT EXISTS message_window AS
        SELECT id, conversation_id, user_id, role, content, created_at
        FROM (
            SELECT
                id, conversation_id, user_id, role, content, created_at,
                ROW_NUMBER() OVER (PARTITION BY conversation_id ORDER BY created_at DESC) AS rn
            FROM messages
        ) ranked
        WHERE rn <= 20;
    """)


def downgrade() -> None:
    op.execute("DROP MATERIALIZED VIEW IF EXISTS message_window;")
    op.drop_index('ix_consolidation_jobs_type_status', table_name='consolidation_jobs')
    op.drop_index('ix_consolidation_jobs_user_id', table_name='consolidation_jobs')
    op.drop_table('consolidation_jobs')

    op.drop_table('procedural_templates')
    op.drop_table('archived_procedural_memories')
    op.drop_table('procedural_memory_invocations')
    op.drop_table('procedural_memory_steps')
    op.execute("DROP INDEX IF EXISTS ix_proc_mem_emb_hnsw;")
    op.drop_table('procedural_memory_embeddings')
    op.execute("DROP TRIGGER IF EXISTS trg_proc_mem_success_rate ON procedural_memories;")
    op.execute("DROP FUNCTION IF EXISTS proc_mem_success_rate_trigger();")
    op.drop_table('procedural_memories')

    op.execute("DROP INDEX IF EXISTS ix_ep_event_emb_hnsw;")
    op.drop_table('episodic_event_embeddings')
    op.drop_table('episodic_events')

    op.drop_table('archived_semantic_memories')
    op.drop_table('semantic_memory_relations')
    op.drop_table('semantic_memory_sources')
    op.execute("DROP INDEX IF EXISTS ix_sem_mem_emb_hnsw;")
    op.drop_table('semantic_memory_embeddings')
    op.drop_table('semantic_memories')

    op.drop_table('quiz_responses')
    op.drop_table('quiz_attempts')
    op.drop_table('quiz_questions')
    op.drop_table('quiz_sets')
    op.drop_table('flashcard_reviews')
    op.drop_table('flashcards')

    op.drop_table('message_citations')
    op.drop_index('ix_messages_user_id', table_name='messages')
    op.drop_constraint('fk_messages_parent', 'messages', type_='foreignkey')
    op.drop_constraint('fk_messages_user_id', 'messages', type_='foreignkey')
    op.drop_column('messages', 'parent_message_id')
    op.drop_column('messages', 'user_id')
    op.drop_column('conversations', 'archived_at')
    op.drop_column('conversations', 'last_message_at')

    op.drop_table('document_tag_map')
    op.drop_table('document_tags')
    op.drop_table('document_pages')

    op.drop_constraint('fk_user_profiles_inst', 'user_profiles', type_='foreignkey')
    op.drop_constraint('fk_user_profiles_level', 'user_profiles', type_='foreignkey')
    op.drop_column('user_profiles', 'preferred_language')
    op.drop_column('user_profiles', 'timezone')
    op.drop_column('user_profiles', 'institution_id')
    op.drop_column('user_profiles', 'academic_level_id')
    op.drop_column('user_profiles', 'full_name')
    op.drop_column('users', 'password_changed_at')
    op.drop_table('institutions')
    op.drop_table('academic_levels')
