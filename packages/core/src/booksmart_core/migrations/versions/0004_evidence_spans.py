"""Evidence spans: where in the book each knowledge object rests.

Dialect-neutral, like the revisions it follows.

A span is two character offsets into the parsed markdown and no text, as a
passage is (ADR 0005, ADR 0006). It goes with its object and with its chapter:
offsets mean something only against the markdown the chapter was detected in.
Both foreign keys are indexed because both are cascades that run on every
re-extraction or re-parse, and Postgres does not index them by itself.

``knowledge_objects.unlocated`` marks an object whose quotes were looked for
and not found. Objects already stored were never looked for, so they take
``false``; the prompt version they record is what says they predate Evidence.

Additive and backfill-free: a book gains Evidence by being extracted again.

Revision ID: 0004
Revises: 0003
Create Date: 2027-01-01
"""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "knowledge_objects",
        sa.Column("unlocated", sa.Boolean(), server_default=sa.false(), nullable=False),
    )
    op.create_table(
        "evidence_spans",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("knowledge_object_id", sa.Uuid(), nullable=False),
        sa.Column("chapter_id", sa.Uuid(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("start_char", sa.Integer(), nullable=False),
        sa.Column("end_char", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["knowledge_object_id"], ["knowledge_objects.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["chapter_id"], ["chapters.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_evidence_spans_knowledge_object_id", "evidence_spans", ["knowledge_object_id"]
    )
    op.create_index("ix_evidence_spans_chapter_id", "evidence_spans", ["chapter_id"])


def downgrade() -> None:
    op.drop_index("ix_evidence_spans_chapter_id", table_name="evidence_spans")
    op.drop_index("ix_evidence_spans_knowledge_object_id", table_name="evidence_spans")
    op.drop_table("evidence_spans")
    op.drop_column("knowledge_objects", "unlocated")
