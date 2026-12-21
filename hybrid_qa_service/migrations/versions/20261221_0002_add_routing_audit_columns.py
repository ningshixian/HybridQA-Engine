"""Add routing audit columns to query_audit_logs."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "20261221_0002"
down_revision = "20260415_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("query_audit_logs", sa.Column("route_name", sa.String(length=64), nullable=True))
    op.add_column("query_audit_logs", sa.Column("calibrated_prob", sa.Float(), nullable=True))
    op.add_column("query_audit_logs", sa.Column("router_tier", sa.String(length=32), nullable=True))


def downgrade() -> None:
    op.drop_column("query_audit_logs", "router_tier")
    op.drop_column("query_audit_logs", "calibrated_prob")
    op.drop_column("query_audit_logs", "route_name")
