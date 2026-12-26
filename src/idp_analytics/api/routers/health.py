"""Service health endpoint across PostgreSQL, ChromaDB, OCR, and NER checkpoints."""

from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import text

from idp_analytics.api.deps import ContainerDep
from idp_analytics.ingestion.ner_runner import list_available_models
from idp_analytics.ingestion.ocr_adapter import get_ocr_status
from idp_analytics.schemas import HealthResponse

router = APIRouter(tags=["health"])


def _check_db(engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


@router.get("/health", response_model=HealthResponse)
def health_check(container: ContainerDep) -> HealthResponse:
    """Verify PostgreSQL rw/ro connectivity, ChromaDB count, OCR backend, and NER models."""
    rw_ok = _check_db(container.rw_engine)
    ro_ok = _check_db(container.ro_engine)

    chroma_ok = False
    chroma_chunks = 0
    if container.vector_store is not None:
        try:
            chroma_chunks = int(container.vector_store.count())
            chroma_ok = True
        except Exception:
            chroma_ok = False

    ocr_info = get_ocr_status(container.settings)
    models = list_available_models()
    overall = "ok" if (rw_ok and ro_ok) else "degraded"
    return HealthResponse(
        status=overall,
        postgres_rw=rw_ok,
        postgres_ro=ro_ok,
        chroma_available=chroma_ok,
        chroma_chunks=chroma_chunks,
        ocr=ocr_info,
        available_ner_models=models,
    )
