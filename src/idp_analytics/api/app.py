"""FastAPI application factory, CORS setup, lifecycle management, and error handlers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from idp_analytics.analytics.llm_client import MissingAPIKeyError
from idp_analytics.api.deps import (
    AppContainer,
    InvalidUUIDError,
    ResourceNotFoundError,
    build_container,
)
from idp_analytics.api.routers import analytics, benchmarks, chat, documents, health
from idp_analytics.ingestion.ocr_adapter import OCRUnavailableError
from idp_analytics.ingestion.service import UnsupportedFileTypeError

DEFAULT_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8501",
    "http://127.0.0.1:8501",
]


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Construct the DocuMind AI FastAPI app with pooled lifecycle dependencies."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        owns = container is None
        active = container if container is not None else build_container()
        application.state.container = active
        try:
            yield
        finally:
            if owns:
                active.close()

    application = FastAPI(
        title="DocuMind AI API",
        version="0.1.0",
        description="Intelligent Document Processing, Human-in-the-Loop Review, & Conversational Analytics API",
        lifespan=lifespan,
    )
    if container is not None:
        application.state.container = container

    application.add_middleware(
        CORSMiddleware,
        allow_origins=DEFAULT_CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(MissingAPIKeyError)
    async def _handle_missing_api_key(_: Request, exc: MissingAPIKeyError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc), "error_type": "MissingAPIKeyError"},
        )

    @application.exception_handler(OCRUnavailableError)
    async def _handle_ocr_unavailable(_: Request, exc: OCRUnavailableError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc), "error_type": "OCRUnavailableError"},
        )

    @application.exception_handler(UnsupportedFileTypeError)
    async def _handle_unsupported_file(_: Request, exc: UnsupportedFileTypeError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"detail": str(exc), "error_type": "UnsupportedFileTypeError"},
        )

    @application.exception_handler(InvalidUUIDError)
    async def _handle_invalid_uuid(_: Request, exc: InvalidUUIDError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc), "error_type": "InvalidUUIDError"},
        )

    @application.exception_handler(ResourceNotFoundError)
    async def _handle_not_found(_: Request, exc: ResourceNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"detail": str(exc), "error_type": "ResourceNotFoundError"},
        )

    application.include_router(health.router)
    application.include_router(analytics.router)
    application.include_router(documents.router)
    application.include_router(chat.router)
    application.include_router(benchmarks.router)
    return application


app = create_app()
