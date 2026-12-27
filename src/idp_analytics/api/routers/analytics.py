"""Analytics summary endpoint backed by PostgreSQL repository aggregations."""

from __future__ import annotations

from fastapi import APIRouter

from idp_analytics.api.deps import ContainerDep
from idp_analytics.schemas import AnalyticsSummaryResponse

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("/summary", response_model=AnalyticsSummaryResponse)
def analytics_summary(
    container: ContainerDep,
) -> AnalyticsSummaryResponse:
    """Return high-level DB counts, reconciliation breakdown, top stores, anomalies, and currencies."""
    return container.doc_repo.get_analytics_summary()
