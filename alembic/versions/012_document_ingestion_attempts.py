"""documents.ingestion_attempts: recovery attempts for stuck documents (reconciler).

Revision ID: 012_document_ingestion_attempts
Revises: 011_retire_legacy_memory
"""
import sqlalchemy as sa
from alembic import op

revision = "012_document_ingestion_attempts"
down_revision = "011_retire_legacy_memory"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("ingestion_attempts", sa.Integer(), nullable=False, server_default="0"))
    op.create_index("ix_documents_status_updated", "documents", ["status", "updated_at"])


def downgrade() -> None:
    op.drop_index("ix_documents_status_updated", table_name="documents")
    op.drop_column("documents", "ingestion_attempts")
