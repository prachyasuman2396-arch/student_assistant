"""Migration: add web_evidence_cards table with HNSW, B-tree, and GIN indexes

Revision ID: 008_add_web_evidence_cards
Revises: 007_backfill_normalized_memories
Create Date: 2026-11-26 22:05:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from pgvector.sqlalchemy import Vector
# Dimensions are hard-coded: migrations must not depend on runtime settings.

# revision identifiers, used by Alembic.
revision = '008_add_web_evidence_cards'
down_revision = '007_backfill_normalized_memories'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'web_evidence_cards',
        sa.Column('card_id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=False),
        sa.Column('conversation_id', sa.String(length=36), nullable=True),
        sa.Column('message_id', sa.String(length=36), nullable=True),
        sa.Column('sub_query', sa.Text(), nullable=False),
        sa.Column('claim', sa.Text(), nullable=False),
        sa.Column('supporting_quote', sa.Text(), nullable=False),
        sa.Column('source_url', sa.Text(), nullable=False),
        sa.Column('source_domain', sa.String(length=255), nullable=False),
        sa.Column('source_publisher', sa.String(length=255), nullable=False, server_default=''),
        sa.Column('source_credibility', sa.Float(), nullable=False, server_default='0.0'),
        sa.Column('content_type', sa.String(length=32), nullable=False, server_default='article'),
        sa.Column('published_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('retrieved_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('confidence', sa.Float(), nullable=False, server_default='0.5'),
        sa.Column('corroborated', sa.Boolean(), nullable=False, server_default=sa.text('false')),
        sa.Column('corroborated_with', postgresql.ARRAY(sa.String(length=36)), nullable=True),
        sa.Column('card_embedding', Vector(1024), nullable=True),
        sa.Column('extraction_meta', sa.JSON(), nullable=True),
        sa.Column('is_active', sa.Boolean(), nullable=False, server_default=sa.text('true')),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['conversation_id'], ['conversations.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['message_id'], ['messages.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('card_id'),
    )
    op.create_index('ix_web_evidence_cards_user_id', 'web_evidence_cards', ['user_id'])
    op.create_index('ix_web_cards_user_domain_ret', 'web_evidence_cards', ['user_id', 'source_domain', 'retrieved_at'])
    op.create_index('ix_web_cards_user_type_ret', 'web_evidence_cards', ['user_id', 'content_type', 'retrieved_at'])
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_web_cards_embedding_hnsw "
        "ON web_evidence_cards USING hnsw (card_embedding vector_cosine_ops);"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_web_cards_corroborated_gin "
        "ON web_evidence_cards USING gin (corroborated_with);"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_web_cards_corroborated_gin;")
    op.execute("DROP INDEX IF EXISTS ix_web_cards_embedding_hnsw;")
    op.drop_index('ix_web_cards_user_type_ret', table_name='web_evidence_cards')
    op.drop_index('ix_web_cards_user_domain_ret', table_name='web_evidence_cards')
    op.drop_index('ix_web_evidence_cards_user_id', table_name='web_evidence_cards')
    op.drop_table('web_evidence_cards')
