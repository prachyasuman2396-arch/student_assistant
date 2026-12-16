"""mcp_audit_logs: durable MCP tool-call audit trail (was an in-memory deque).

Revision ID: 013_mcp_audit_logs
Revises: 012_document_ingestion_attempts
"""
import sqlalchemy as sa
from alembic import op

revision = "013_mcp_audit_logs"
down_revision = "012_document_ingestion_attempts"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "mcp_audit_logs",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("user_id", sa.String(length=36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("tool_name", sa.String(length=128), nullable=False),
        sa.Column("arguments_redacted", sa.JSON(), nullable=False),
        sa.Column("success", sa.Boolean(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("latency_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("request_id", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_mcp_audit_user_created", "mcp_audit_logs", ["user_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_mcp_audit_user_created", table_name="mcp_audit_logs")
    op.drop_table("mcp_audit_logs")
