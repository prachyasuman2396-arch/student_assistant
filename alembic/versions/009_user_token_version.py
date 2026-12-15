"""Add users.token_version for access/refresh token revocation.

Revision ID: 009_user_token_version
Revises: 008_add_web_evidence_cards
"""
import sqlalchemy as sa
from alembic import op

revision = "009_user_token_version"
down_revision = "008_add_web_evidence_cards"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column("token_version", sa.Integer(), nullable=False, server_default="0"),
    )


def downgrade() -> None:
    op.drop_column("users", "token_version")
