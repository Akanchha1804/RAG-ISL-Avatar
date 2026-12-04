"""human_ratings table (Slide 13, stage 7: BLEU + ratings)

Revision ID: 005
Revises: 004
Create Date: 2026-12-04
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision: str = "005"
down_revision: Union[str, None] = "004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "human_ratings",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("input_text", sa.Text, nullable=False),
        sa.Column("glosses", sa.Text, nullable=False),
        sa.Column("method", sa.String(30), nullable=True),
        sa.Column("use_rag", sa.Boolean, nullable=True),
        sa.Column("rating", sa.Integer, nullable=False),
        sa.Column("comment", sa.Text, nullable=True),
        sa.Column("rater", sa.String(60), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("idx_human_ratings_created", "human_ratings", ["created_at"])
    op.create_index("idx_human_ratings_use_rag", "human_ratings", ["use_rag"])
    op.create_check_constraint(
        "ck_human_ratings_range", "human_ratings", "rating BETWEEN 1 AND 5"
    )


def downgrade() -> None:
    op.drop_constraint("ck_human_ratings_range", "human_ratings", type_="check")
    op.drop_index("idx_human_ratings_use_rag")
    op.drop_index("idx_human_ratings_created")
    op.drop_table("human_ratings")
