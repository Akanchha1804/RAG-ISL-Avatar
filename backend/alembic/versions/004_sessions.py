"""sessions table + translation_history.session_id (Slide 15: stores sessions)

Revision ID: 004
Revises: 003
Create Date: 2026-12-03
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID

revision: str = '004'
down_revision: Union[str, None] = '003'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'sessions',
        sa.Column('id', UUID(as_uuid=True), primary_key=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.text('now()')),
        sa.Column('last_seen_at', sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.text('now()')),
        sa.Column('turns', sa.Integer, nullable=False, server_default='0'),
        sa.Column('last_input', sa.Text, nullable=True),
    )
    op.create_index('idx_sessions_last_seen', 'sessions', ['last_seen_at'])

    op.add_column(
        'translation_history',
        sa.Column('session_id', UUID(as_uuid=True), nullable=True),
    )
    op.create_foreign_key(
        'fk_translation_history_session',
        'translation_history',
        'sessions',
        ['session_id'],
        ['id'],
        ondelete='SET NULL',
    )
    op.create_index(
        'idx_translation_history_session', 'translation_history', ['session_id']
    )


def downgrade() -> None:
    op.drop_index('idx_translation_history_session', table_name='translation_history')
    op.drop_constraint(
        'fk_translation_history_session', 'translation_history', type_='foreignkey'
    )
    op.drop_column('translation_history', 'session_id')
    op.drop_index('idx_sessions_last_seen', table_name='sessions')
    op.drop_table('sessions')
