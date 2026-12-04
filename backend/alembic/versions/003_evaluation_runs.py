"""evaluation_runs table (RAG ON/OFF scores persisted for the DFD)

Revision ID: 003
Revises: 002
Create Date: 2026-12-03
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID

revision: str = '003'
down_revision: Union[str, None] = '002'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'evaluation_runs',
        sa.Column('id', UUID(as_uuid=True), primary_key=True),
        sa.Column('run_name', sa.String(120), nullable=False),
        sa.Column('split', sa.String(20), nullable=True),
        sa.Column('top_k', sa.Integer, nullable=True),
        sa.Column('n', sa.Integer, nullable=True),
        sa.Column('model_available', sa.Boolean, nullable=True),
        sa.Column('context_capable', sa.Boolean, nullable=True),
        sa.Column('exact_match_on', sa.Integer, nullable=True),
        sa.Column('exact_match_off', sa.Integer, nullable=True),
        sa.Column('bleu_on', sa.Float, nullable=True),
        sa.Column('bleu_off', sa.Float, nullable=True),
        sa.Column('rouge_on', sa.Float, nullable=True),
        sa.Column('rouge_off', sa.Float, nullable=True),
        sa.Column('delta_bleu', sa.Float, nullable=True),
        sa.Column('artifact_path', sa.String(500), nullable=True),
        sa.Column('payload', sa.JSON, nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index('idx_evaluation_runs_created', 'evaluation_runs', ['created_at'])
    op.create_index('idx_evaluation_runs_split', 'evaluation_runs', ['split'])


def downgrade() -> None:
    op.drop_index('idx_evaluation_runs_split')
    op.drop_index('idx_evaluation_runs_created')
    op.drop_table('evaluation_runs')
