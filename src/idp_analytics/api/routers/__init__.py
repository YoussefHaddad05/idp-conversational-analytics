"""FastAPI sub-routers for DocuMind AI backend endpoints."""

from idp_analytics.api.routers import analytics, benchmarks, chat, documents, health

__all__ = ["analytics", "benchmarks", "chat", "documents", "health"]
