"""A failed Stage's row on a Run.

Dialect-neutral, like the revisions it follows.

A Run kept a row for each Stage that completed and none for the one that
failed, so what the failed Stage spent was recorded nowhere. A Stage that fails
because a completion ran out of output budget now leaves a row too, and
``run_stages.failed`` is what keeps that row from being read as a completed
Stage's.

Additive and backfill-free: every row written before this is a completed
Stage's, so ``false`` is the truth about all of them.

Revision ID: 0005
Revises: 0004
Create Date: 2027-01-02
"""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "run_stages",
        sa.Column("failed", sa.Boolean(), server_default=sa.false(), nullable=False),
    )


def downgrade() -> None:
    op.drop_column("run_stages", "failed")
