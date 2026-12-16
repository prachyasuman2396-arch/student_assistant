"""One embedding config: drop the legacy 384-dim columns; tag every chunk with its model.

- document_chunks.embedding (384-dim fastembed, never written by current ingestion): dropped.
- episodic_memories.embedding (384-dim, never written): dropped.
- document_chunks.embedding_model / embedding_dim: which model produced dense_embedding.
  Retrieval refuses to mix models. Existing rows are backfilled from documents.embedding_model.
- documents.embedding_dimension.

Dimensions and model names are hard-coded: migrations never read runtime settings.

Revision ID: 010_single_embedding_config
Revises: 009_user_token_version
"""
import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision = "010_single_embedding_config"
down_revision = "009_user_token_version"
branch_labels = None
depends_on = None

DENSE_DIM = 1024  # vector(1024) on document_chunks.dense_embedding (migration 005)
LEGACY_DIM = 384


def upgrade() -> None:
    op.add_column("document_chunks", sa.Column("embedding_model", sa.String(length=128), nullable=True))
    op.add_column("document_chunks", sa.Column("embedding_dim", sa.Integer(), nullable=True))
    op.add_column("documents", sa.Column("embedding_dimension", sa.Integer(), nullable=True))

    op.execute(
        f"""
        UPDATE document_chunks AS c
           SET embedding_model = COALESCE(d.embedding_model, 'BAAI/bge-m3'),
               embedding_dim = {DENSE_DIM}
          FROM documents AS d
         WHERE d.id = c.document_id AND c.dense_embedding IS NOT NULL
        """
    )
    op.execute(
        f"UPDATE documents SET embedding_dimension = {DENSE_DIM} WHERE embedding_model IS NOT NULL"
    )
    op.create_index(
        "ix_doc_chunks_user_embedding_model", "document_chunks", ["user_id", "embedding_model"], unique=False
    )

    op.drop_column("document_chunks", "embedding")
    op.drop_column("episodic_memories", "embedding")


def downgrade() -> None:
    op.add_column("episodic_memories", sa.Column("embedding", Vector(LEGACY_DIM), nullable=True))
    op.add_column("document_chunks", sa.Column("embedding", Vector(LEGACY_DIM), nullable=True))
    op.drop_index("ix_doc_chunks_user_embedding_model", table_name="document_chunks")
    op.drop_column("documents", "embedding_dimension")
    op.drop_column("document_chunks", "embedding_dim")
    op.drop_column("document_chunks", "embedding_model")
